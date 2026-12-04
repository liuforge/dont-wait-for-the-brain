"""E3 的慢规划器：通用 VLM（本地 Qwen3-VL-8B 零样本，OpenAI 兼容接口）给出子目标**文字**，可一次向前规划多个。

分工（lookahead_accuracy.py 的结论）：8B 的子目标文字可靠（切换时 +1/+2/+3 步 80/72/70%），坐标不可用
（经常不给，或用 0–1000 尺度）。所以文字来自规划器，坐标由定位器给：env.ground(子目标名) 用环境自己的
定位函数，按**定位那一刻**的画面算——规划时定位（坐标随计划变旧）或采用时重新定位（E2c 的刷新）。
规划器说错了子目标，VLA 就拿到错的子目标（连同那个子目标的坐标）；说出本回合不存在的子目标，只给文字。

提示词与 planner_accuracy.py / lookahead_accuracy.py 相同：原版各任务 grounded 系统提示 + 任务目标 +
已采用子目标历史 + 8 帧历史画面 + 当前画面。回答逐行对齐到该任务的子目标模板集合（训练集收集）。
"""
from __future__ import annotations

import base64
import importlib.util
import io
import json
import re
import time
import urllib.request
from typing import Any, Optional

import numpy as np

from . import S15_ROOT

PROMPTS = f"{S15_ROOT}/robomme_policy_learning/examples/robomme/subgoal_prediction/gemini/prompts"
VOCAB = f"{S15_ROOT}/runs/planner_acc/vocab_train.json"


def norm(s: str) -> str:
    s = re.sub(r"<[^>]*>", " ", (s or "").lower())
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", s).split())


def align(answer: str, voc: list[str]) -> Optional[str]:
    """把一行回答对齐到模板集合（词集合 Jaccard 最大）；返回模板原文。"""
    ans = norm(answer)
    if not ans:
        return None
    nv = {norm(v): v for v in voc}
    if ans in nv:
        return nv[ans]
    at = set(ans.split())
    best = max(nv, key=lambda v: (len(at & set(v.split())) / len(at | set(v.split())), -abs(len(v) - len(ans))))
    return nv[best]


def load_prompt(task: str) -> str:
    spec = importlib.util.spec_from_file_location(task, f"{PROMPTS}/{task}.py")
    m = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(m)
        return getattr(m, f"{task}_SYSTEM_PROMPT_GROUNDED", None) or getattr(m, f"{task}_SYSTEM_PROMPT")
    except Exception:
        return open(f"{PROMPTS}/{task}.py").read()


def b64(img: np.ndarray) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(np.asarray(img)).resize((256, 256), Image.NEAREST).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class VLMPlanner:
    def __init__(self, env: Any, task: str, port: int = 8300, model: str = "qwen3vl-8B", host: str = "127.0.0.1",
                 vocab_path: str = VOCAB, field: str = "grounded", frame_stride: int = 10, timeout: float = 180,
                 retries: int = 2, think_budget: int = 0):
        self.env, self.task, self.field = env, task, field
        self.url = f"http://{host}:{port}/v1/chat/completions"
        self.model, self.timeout, self.retries = model, timeout, retries
        self.voc = json.load(open(vocab_path))[task]
        self.system = load_prompt(task)
        self.frame_stride = frame_stride
        self.history: list[str] = []        # 已采用计划的子目标名
        self.frames: list[np.ndarray] = []  # 本回合画面（每 frame_stride 步存一帧），用于 8 帧历史
        self.log: list[dict] = []
        self._t = 0
        self.grounder = None                # 评审意见 1：设置后坐标由真实定位器给（vlm_grounder.VLMGrounder），不用仿真器
        # 推理型规划器（Qwen3-VL-Thinking）：思考最多 think_budget 个 token，没想完就补上 </think> 强制作答（budget forcing）
        self.think_budget = think_budget
        self.llm: list[dict] = []           # 每次调用：时刻、思考/回答 token、是否被截断、耗时

    # —— 环境侧钩子 ——
    def start(self, task_goal: str, init_images: list) -> None:
        self.goal = task_goal
        self.history.clear()
        self.frames = [np.asarray(f) for f in init_images[::max(1, len(init_images) // 8 or 1)]]

    def observe(self, img: np.ndarray, t: int) -> None:
        if t % self.frame_stride == 0:
            self.frames.append(np.asarray(img))

    # —— 调用 VLM ——
    def _ask(self, img: np.ndarray, n: int, current: Optional[str], step: int = 0) -> list[str]:
        idx = np.linspace(0, max(len(self.frames) - 1, 0), 8).astype(int) if self.frames else []
        frames = [b64(self.frames[i]) for i in idx] + [b64(img)]
        hist = "; ".join(self.history) if self.history else "none"
        if current is None:
            ask = f"Predict the next {n} grounded language subgoals, in order, starting from the one to execute now."
        else:
            ask = (f"The robot is currently executing: {current}\n"
                   f"Predict the next {n} grounded language subgoals that come AFTER the current one, in order.")
        user = [{"type": "image_url", "image_url": {"url": u}} for u in frames]
        user.append({"type": "text", "text": f"The task goal is: {self.goal}\n"
                                             f"The history of previous grounded language subgoals are: {hist}\n"
                                             "The first 8 images are the history of this episode, the last image is the current observation.\n"
                                             f"{ask}\nAnswer with exactly one subgoal per line and nothing else."})
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": user}]
        t0 = time.time()
        if not self.think_budget:
            text = self._post({"model": self.model, "max_tokens": 64 * n + 32, "temperature": 0.0, "messages": msgs})[0]
        else:
            think, finish, ntok = self._post({"model": self.model, "max_tokens": self.think_budget, "temperature": 0.6,
                                              "top_p": 0.95, "seed": 0, "messages": msgs})
            forced = "</think>" not in think
            text, ans_tok = think, 0
            if forced:   # 思考被截断：把已想的内容作为 assistant 前缀，补上结束标记，接着生成回答
                prefix = think + "\n\nConsidering the limited time, I have to give the answer now.\n</think>\n\n"
                ans, _, ans_tok = self._post({"model": self.model, "max_tokens": 64 * n + 32, "temperature": 0.0,
                                              "messages": msgs + [{"role": "assistant", "content": prefix}],
                                              "continue_final_message": True, "add_generation_prompt": False})
                text = prefix + ans
            self.llm.append({"t": step, "n": n, "think_tokens": ntok, "answer_tokens": ans_tok, "forced": forced,
                             "finish": finish, "sec": round(time.time() - t0, 2)})
        lines = [re.sub(r"^\s*(\d+[.)]|[-*])\s*", "", x).strip() for x in text.split("</think>")[-1].splitlines()]
        names = [align(x, self.voc) for x in lines if x.strip()]
        return [x for x in names if x][:n]

    def _post(self, body: dict) -> tuple[str, str, int]:
        data = json.dumps(body).encode()
        for attempt in range(self.retries + 1):   # 服务被看门狗重启时会短暂不可用：重试，仍失败则本回合记为 error
            try:
                req = urllib.request.Request(self.url, data=data, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out = json.load(r)
                c = out["choices"][0]
                return c["message"].get("content") or "", c.get("finish_reason") or "", out.get("usage", {}).get("completion_tokens", 0)
            except Exception:
                if attempt == self.retries:
                    raise
                time.sleep(30)

    def _content(self, slot: dict, name: Optional[str], t: int, kind: str, depth: int = 0, img=None) -> dict:
        """slot = 环境真值给的调度键（task_index / simple）；内容 = 预测的子目标名 + 此刻定位的坐标。"""
        if name is None:   # 没给出这么多行：退回到上一行的子目标（不编造真值）
            name = self.history[-1] if self.history else ""
        grounded = self.env.ground(name) if name else ""
        if getattr(self, "grounder", None) is not None and img is not None and grounded:
            grounded = self.grounder.ground(img, grounded, kind, t)
        correct = norm(name) == norm(slot["simple"])
        self.log.append({"t": t, "kind": kind, "depth": depth, "task_index": slot["task_index"], "pred": name,
                         "truth": slot["simple"], "correct": correct})   # depth：向前规划的第几个（0 = 当场）
        return dict(slot) | {self.field: grounded, "_name": name, "_correct": correct}

    def plan_now(self, img: np.ndarray, orc: dict, step: int) -> dict:
        names = self._ask(img, 1, None, step)
        return self._content(orc, names[0] if names else None, step, "now", img=img)

    def rollout(self, img: np.ndarray, plans: list[dict], active: Optional[dict], step: int,
                queued: Optional[list[dict]] = None) -> list[dict]:
        """一次调用向前规划 len(plans) 个；"当前在做"= 排队计划里最后一个，否则是当前计划。"""
        chain = [p for p in ([active] if active is not None else []) + list(queued or []) if p is not None]
        current = chain[-1].get("_name", chain[-1].get("simple")) if chain else None
        names = self._ask(img, len(plans), current, step)
        return [self._content(p, names[i] if i < len(names) else (names[-1] if names else None), step, "ahead", i + 1,
                              img=img) for i, p in enumerate(plans)]

    def reground(self, img: np.ndarray, cached: dict, step: int) -> dict:
        """采用时按此刻画面给同一个子目标重新定位（子目标文字不变）。"""
        name = cached.get("_name")
        if not name:
            return cached
        self.log.append({"t": step, "kind": "reground", "task_index": cached["task_index"], "pred": name})
        g = self.env.ground(name)
        if getattr(self, "grounder", None) is not None:
            g = self.grounder.ground(img, g, "reground", step)
        return dict(cached) | {self.field: g}

    def on_adopt(self, plan: Optional[dict]) -> None:
        if plan is None or "_name" not in plan:
            return
        if not self.history or self.history[-1] != plan["_name"]:
            self.history.append(plan["_name"])
