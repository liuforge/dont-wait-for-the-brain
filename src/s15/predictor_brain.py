"""真实大脑：用 RoboMME 官方微调的子目标预测器（scripts/serve_predictor.py）生成计划内容。

调度（计划属于哪个子任务、何时请求）仍按环境真值，只把"计划内容"换成预测器的输出：
  - 内容字典沿用 oracle 的 task_index / simple 作为调度键，grounded 换成预测文本（VLA 实际看到的）
  - 历史 = 已生效计划的预测文本（与上游一致：坐标替换成 <bbox>，坐标另列）
  - 向前展开：同一画面，把前一个预测接进历史再问下一个
  - 采用时刷新坐标：按当前画面再问一次；预测出的子目标与计划一致（去坐标后相同）才换坐标，否则保留原计划
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import urllib.request
from typing import Optional

import numpy as np


def strip_coords(s: str) -> str:
    """去掉坐标，用于比较两个子目标是否是同一件事。"""
    s = re.sub(r"<\|box_start\|>.*?<\|box_end\|>|<bbox>|<\s*\d+\s*,\s*\d+\s*>", " ", s or "")
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", s.lower()).split())


class PredictorClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 8400, timeout: float = 120):
        self.url = f"http://{host}:{port}/predict"
        self.timeout = timeout

    def predict(self, **req) -> dict:
        r = urllib.request.Request(self.url, data=json.dumps(req).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=self.timeout) as f:
            out = json.load(f)
        if "error" in out:
            raise RuntimeError(f"predictor: {out['error']}")
        return out


class RealPlanner:
    def __init__(self, client: PredictorClient, subgoal_field: str = "grounded"):
        self.client = client
        self.field = subgoal_field
        self.tmp = tempfile.mkdtemp(prefix="s15_pred_")
        self.history: list[tuple[str, list]] = []   # 已生效计划：(带 <bbox> 的文本, 坐标列表)
        self.n_calls = 0
        self.log: list[dict] = []

    def start(self, task_goal: str, init_images: list) -> None:
        """与上游 start_new_episode 一致：开局缓冲区去掉最后一帧，非空就存成 30 fps 视频（视频演示类任务的演示）。"""
        import imageio
        self.task_goal = task_goal
        frames = list(init_images[:-1])
        self.video_path = None
        if frames:
            self.video_path = os.path.join(self.tmp, "demo.mp4")
            imageio.mimsave(self.video_path, frames, fps=30)
        self.history.clear()

    def _ask(self, img: np.ndarray, history: list[tuple[str, list]], step: int) -> dict:
        import imageio
        path = os.path.join(self.tmp, f"q{self.n_calls}.png")
        imageio.imwrite(path, np.asarray(img))
        self.n_calls += 1
        out = self.client.predict(task_goal=self.task_goal, video_path=self.video_path, image_path=path,
                                  history=[h for h, _ in history], bboxes=[b for _, bs in history for b in bs], step=step)
        os.remove(path)
        return out

    def _fill(self, plan: dict, out: dict) -> dict:
        truth = plan[self.field]
        return dict(plan) | {self.field: out["vla"], "_hist": out["hist"], "_bbox": out["bbox"], "_truth": truth,
                             "_correct": strip_coords(out["hist"]) == strip_coords(truth)}

    def plan_now(self, img: np.ndarray, orc: dict, step: int) -> dict:
        out = self._ask(img, self.history, step)
        p = self._fill(orc, out)
        self.log.append({"t": step, "kind": "now", "task_index": orc["task_index"], "pred": out["hist"],
                         "truth": orc[self.field], "correct": p["_correct"], "lat": out["latency_s"]})
        return p

    def rollout(self, img: np.ndarray, plans: list[dict], active: Optional[dict], step: int,
                queued: Optional[list[dict]] = None) -> list[dict]:
        """同一画面向前展开。历史 = 已生效计划 +（当前计划若还没进历史）+ 已在缓存里排队、排在这批之前的计划
        + 本次已展开的预测。漏掉排队的计划会让预测器以为那几步还没做，重复给出它们。"""
        hist = list(self.history)
        for prev in ([active] if active is not None else []) + list(queued or []):
            if "_hist" in prev and (not hist or hist[-1][0] != prev["_hist"]):
                hist.append((prev["_hist"], prev["_bbox"]))
        res = []
        for plan in plans:
            out = self._ask(img, hist, step)
            p = self._fill(plan, out)
            res.append(p)
            self.log.append({"t": step, "kind": "ahead", "task_index": plan["task_index"], "pred": out["hist"],
                             "truth": plan[self.field], "correct": p["_correct"], "lat": out["latency_s"]})
            if not hist or hist[-1][0] != out["hist"]:
                hist.append((out["hist"], out["bbox"]))
        return res

    def reground(self, img: np.ndarray, cached: dict, step: int) -> dict:
        out = self._ask(img, self.history, step)
        same = strip_coords(out["hist"]) == strip_coords(cached.get("_hist", ""))
        self.log.append({"t": step, "kind": "reground", "task_index": cached["task_index"], "pred": out["hist"],
                         "same_subgoal": same, "lat": out["latency_s"]})
        if not same:
            return cached
        return dict(cached) | {self.field: out["vla"], "_hist": out["hist"], "_bbox": out["bbox"]}

    def on_adopt(self, plan: Optional[dict]) -> None:
        if plan is None or "_hist" not in plan:
            return
        if not self.history or self.history[-1][0] != plan["_hist"]:
            self.history.append((plan["_hist"], plan["_bbox"]))
