"""评审意见 1：真实定位器替换仿真器的坐标。

通用 VLM（本地 Qwen3-VL-8B，零样本，OpenAI 兼容接口）按**给定的子目标文字**在当前前视图上框出目标，
取框中心换算成 RoboMME grounded 子目标用的 `<y, x>`（256×256 前视图像素）。只替换坐标，文字不变；
没有坐标的子目标（如 "put the cube on the table"）原样返回。

与官方微调的子目标预测器不同：那个模型根据历史**预测下一步做什么**，在切换时刻会滞后（还说上一步）；
这里的任务是"给定文字、找出物体"，不需要判断子任务是否已切换。

shadow=True：照常调用并记录（坐标约定校准、误差统计），但返回仿真器的坐标，不影响控制。
每次调用都记录与仿真器坐标（同一画面、同一文字）的像素误差，可按调用类型（请求 / 预取 / 采用时重新定位）分析。
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.request
from typing import Optional

import numpy as np

from .vlm_planner import b64

COORD = re.compile(r"\s*at\s*<\s*(\d+)\s*,\s*(\d+)\s*>")


def parse_box(text: str) -> Optional[list[float]]:
    """从回答里取第一个 bbox_2d（四个数）；也接受 point_2d（两个数，当作退化框）。"""
    m = re.search(r'"?bbox_2d"?\s*:\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]', text)
    if m:
        return [float(v) for v in m.groups()]
    m = re.search(r'"?point_2d"?\s*:\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]', text)
    if m:
        x, y = (float(v) for v in m.groups())
        return [x, y, x, y]
    return None


class VLMGrounder:
    def __init__(self, port: int = 8300, model: str = "qwen3vl-8B", host: str = "127.0.0.1", size: int = 256,
                 scale: float = 1000.0, shadow: bool = False, timeout: float = 120, retries: int = 2, prompt: str = "v1"):
        self.url = f"http://{host}:{port}/v1/chat/completions"
        self.model, self.size, self.scale, self.shadow = model, size, scale, shadow
        self.timeout, self.retries, self.prompt = timeout, retries, prompt
        self.log: list[dict] = []

    PROMPTS = {
        "v1": ('A robot arm will execute this instruction: "{i}".\n'
               "Locate the object or place the instruction refers to (the object to pick up, "
               "the target to move to or put on, or the button to press). "
               'Output only JSON: {{"bbox_2d": [x1, y1, x2, y2]}}'),
        # v2（验证集校准后）：v1 在 "place ... onto the target" 上框的是夹爪里的方块而不是目标（误差 23–86 px）
        "v2": ('A robot arm will execute this instruction: "{i}".\n'
               "Return the bounding box of the place this instruction sends the robot to:\n"
               '- "pick up X": the object X;\n'
               '- "place/put ... onto the target / into the bin": the target or bin where the object goes, '
               "NOT the object being carried;\n"
               '- "move to the top of the ... target": that target;\n'
               '- "press the ... button": that button.\n'
               'Output only JSON: {{"bbox_2d": [x1, y1, x2, y2]}}'),
        # v3（验证集校准后）：v2 把 "left-side target" 框成图像左侧的目标；这台前视相机对着机器人，左右是镜像的
        "v3": ('A robot arm will execute this instruction: "{i}".\n'
               "Return the bounding box of the place this instruction sends the robot to:\n"
               '- "pick up X": the object X;\n'
               '- "place/put ... onto the target / into the bin": the target or bin where the object goes, '
               "NOT the object being carried;\n"
               '- "move to the top of the ... target": that target;\n'
               '- "press the ... button": that button.\n'
               "Left and right in the instruction are the ROBOT's left and right. This front camera faces the robot, "
               "so the robot's left side appears on the RIGHT side of the image and its right side on the LEFT.\n"
               'Output only JSON: {{"bbox_2d": [x1, y1, x2, y2]}}'),
        # v4（验证集校准后）：v3 的文字说明不起作用（模型仍按图像左右选，"move to the top" 误差 118 px）。
        # 相机朝向固定已知，改为确定性换算：把指令里机器人坐标系的 left/right 换成图像里的 right/left 再问。
        "v4": ('A robot arm will execute this instruction: "{i}".\n'
               "Return the bounding box of the place this instruction sends the robot to:\n"
               '- "pick up X": the object X;\n'
               '- "place/put ... onto the target / into the bin": the target or bin where the object goes, '
               "NOT the object being carried;\n"
               '- "move to the top of the ... target": that target;\n'
               '- "press the ... button": that button.\n'
               "Left and right refer to the left and right of the IMAGE.\n"
               'Output only JSON: {{"bbox_2d": [x1, y1, x2, y2]}}'),
    }

    @staticmethod
    def mirror_lr(text: str) -> str:
        """机器人坐标系 → 前视图像坐标系：left ↔ right。"""
        return re.sub(r"\b(left|right)\b", lambda m: "right" if m.group(1) == "left" else "left", text)

    def _ask(self, img: np.ndarray, instruction: str) -> str:
        if self.prompt == "v4":
            instruction = self.mirror_lr(instruction)
        user = [{"type": "image_url", "image_url": {"url": b64(img)}},
                {"type": "text", "text": self.PROMPTS[self.prompt].format(i=instruction)}]
        body = {"model": self.model, "max_tokens": 64, "temperature": 0.0, "messages": [{"role": "user", "content": user}]}
        data = json.dumps(body).encode()
        for attempt in range(self.retries + 1):
            try:
                req = urllib.request.Request(self.url, data=data, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.load(r)["choices"][0]["message"].get("content") or ""
            except Exception:
                if attempt == self.retries:
                    raise
                time.sleep(30)
        return ""

    def to_yx(self, box: list[float]) -> tuple[int, int]:
        """框中心 → 256×256 像素的 (y, x)。Qwen3-VL 的框是 0–1000 相对坐标、顺序 (x1, y1, x2, y2)。"""
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        k = self.size / self.scale
        return (int(round(min(max(cy * k, 0), self.size - 1))), int(round(min(max(cx * k, 0), self.size - 1))))

    def ground(self, img: np.ndarray, text: str, kind: str = "", t: int = 0) -> str:
        """text：带仿真器坐标的 grounded 子目标（作为文字来源和误差参照）。返回换成 VLM 坐标的文字。"""
        m = COORD.search(text or "")
        if not m:
            return text
        instruction = " ".join(COORD.sub(" ", text).split())
        t0 = time.perf_counter()
        raw = self._ask(img, instruction)
        dt = time.perf_counter() - t0
        box = parse_box(raw)
        gt = (int(m.group(1)), int(m.group(2)))
        rec = {"t": t, "kind": kind, "text": instruction, "gt": gt, "raw": raw[:120], "latency_s": round(dt, 3)}
        if box is None:
            self.log.append(rec | {"err": None})
            return text   # 没给出框：退回到原文（记为失败，单独统计）
        yx = self.to_yx(box)
        rec |= {"box": box, "yx": yx, "err": round(float(np.hypot(yx[0] - gt[0], yx[1] - gt[1])), 1)}
        self.log.append(rec)
        if self.shadow:
            return text
        return text[:m.start()] + f" at <{yx[0]}, {yx[1]}>" + text[m.end():]

    def apply(self, img: np.ndarray, plan: Optional[dict], field: str, kind: str, t: int) -> Optional[dict]:
        if plan is None or not plan.get(field):
            return plan
        return dict(plan) | {field: self.ground(img, plan[field], kind, t)}


ANY_COORD = re.compile(r"<\s*(\d+)\s*,\s*(\d+)\s*>")


class NoiseGrounder:
    """E25：受控定位噪声。坐标仍取自仿真器（定位时刻的画面），每次定位各轴加独立高斯噪声 σ 像素，截到 256×256 内。
    各轴 σ = 10 时径向误差中位约 11.8 px，与 8B 零样本定位器在闭环里的中位误差（12.5 px）相当。
    随机数按 (种子, 任务, 回合, 第几次定位) 决定，可复现；与 VLMGrounder 同接口（apply / ground / log）。"""

    def __init__(self, sigma: float, key: tuple = (0,), size: int = 256):
        self.sigma, self.key, self.size = sigma, key, size
        self.n = 0
        self.log: list[dict] = []

    def ground(self, img, text: str, kind: str = "", t: int = 0) -> str:
        m = ANY_COORD.search(text or "")
        if not m or self.sigma <= 0:
            return text
        seed = int.from_bytes(hashlib.sha256("|".join(map(str, (*self.key, self.n))).encode()).digest()[:8], "big")
        self.n += 1
        dy, dx = np.random.default_rng(seed).normal(0.0, self.sigma, 2)
        gt = (int(m.group(1)), int(m.group(2)))
        y = int(round(min(max(gt[0] + dy, 0), self.size - 1)))
        x = int(round(min(max(gt[1] + dx, 0), self.size - 1)))
        self.log.append({"t": t, "kind": kind, "gt": gt, "yx": (y, x), "err": round(float(np.hypot(y - gt[0], x - gt[1])), 1)})
        return text[:m.start()] + f"<{y}, {x}>" + text[m.end():]

    def apply(self, img, plan: Optional[dict], field: str, kind: str, t: int) -> Optional[dict]:
        if plan is None or not plan.get(field):
            return plan
        return dict(plan) | {field: self.ground(img, plan[field], kind, t)}
