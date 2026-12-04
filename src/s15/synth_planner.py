"""E23 合成规划器：准确率可控的子目标文字，用来在受控条件下检验"可知性感知视野"。

真值来自环境（调度键 = oracle 的 task_index / simple），文字按设定的准确率出错：
  向前看 d 个子任务（d = 目标子任务序号 − 请求时正在执行的子任务序号；当场请求 d = 0）时正确的概率
  a(d) = p · decay^d。
每个 (回合, 子任务) 抽一个固定的均匀数 u，u < a(d) 才说对——同一个子目标在反应式（d = 0）与提前规划（d ≥ 1）
下共用 u，所以两种调度面对的是同一个规划器，差别只来自何时、向前多远去问；也保证"问得越近越不容易错"。
说错时换成本任务模板集合里另一个子目标（同样由 u 所在的回合种子决定），坐标照真实规划器的做法由环境按该名字给出。
不调用任何模型，延迟仍由 DelayedBrain 注入。
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Optional

import numpy as np

from .vlm_planner import VOCAB, norm


def _u(*key) -> float:
    h = hashlib.sha256("|".join(map(str, key)).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


class SynthPlanner:
    def __init__(self, env: Any, task: str, episode: int, p: float = 1.0, decay: float = 1.0, seed: int = 0,
                 vocab_path: str = VOCAB, field: str = "grounded", voc: Optional[list[str]] = None):
        self.env, self.task, self.field = env, task, field
        self.p, self.decay = p, decay
        self.key = (seed, task, episode)
        self.voc = voc if voc is not None else json.load(open(vocab_path))[task]
        self.history: list[str] = []
        self.log: list[dict] = []
        self.llm: list[dict] = []
        self.grounder = None

    def start(self, task_goal: str, init_images: list) -> None:
        self.history.clear()

    def observe(self, img: np.ndarray, t: int) -> None:
        pass

    def acc(self, d: int) -> float:
        return self.p * self.decay ** max(int(d), 0)

    def _name(self, slot: dict, d: int) -> str:
        k = slot["task_index"]
        if _u(*self.key, k) < self.acc(d):
            return slot["simple"]
        wrong = [v for v in self.voc if norm(v) != norm(slot["simple"])]
        if not wrong:
            return slot["simple"]
        return wrong[int(_u(*self.key, k, "wrong") * len(wrong))]

    def _content(self, slot: dict, name: str, t: int, kind: str, depth: int, img=None) -> dict:
        grounded = self.env.ground(name) if name else ""
        if self.grounder is not None and img is not None and grounded:
            grounded = self.grounder.ground(img, grounded, kind, t)
        correct = norm(name) == norm(slot["simple"])
        self.log.append({"t": t, "kind": kind, "depth": depth, "task_index": slot["task_index"], "pred": name,
                         "truth": slot["simple"], "correct": correct})
        return dict(slot) | {self.field: grounded, "_name": name, "_correct": correct}

    def plan_now(self, img: np.ndarray, orc: dict, step: int) -> dict:
        return self._content(orc, self._name(orc, 0), step, "now", 0, img=img)

    def rollout(self, img: np.ndarray, plans: list[dict], active: Optional[dict], step: int,
                queued: Optional[list[dict]] = None) -> list[dict]:
        k0 = active["task_index"] if active is not None else (plans[0]["task_index"] - 1 if plans else 0)
        out = []
        for p in plans:
            d = p["task_index"] - k0
            out.append(self._content(p, self._name(p, d), step, "ahead", d, img=img))
        return out

    def reground(self, img: np.ndarray, cached: dict, step: int) -> dict:
        name = cached.get("_name")
        if not name:
            return cached
        self.log.append({"t": step, "kind": "reground", "task_index": cached["task_index"], "pred": name})
        g = self.env.ground(name)
        if self.grounder is not None:
            g = self.grounder.ground(img, g, "reground", step)
        return dict(cached) | {self.field: g}

    def on_adopt(self, plan: Optional[dict]) -> None:
        if plan is None or "_name" not in plan:
            return
        if not self.history or self.history[-1] != plan["_name"]:
            self.history.append(plan["_name"])
