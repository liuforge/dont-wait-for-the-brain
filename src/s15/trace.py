"""E2.1 轨迹记录：给剩余步数预测器收集训练数据。

每步记录关节状态和动作；每 stride 步记录一帧缩小的主视角和腕部图像。
标签（每步所处的子任务序号、距离子任务结束还有多少步）事后由回合日志里的 switches 计算，不在这里算。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _shrink(img: np.ndarray, size: int) -> np.ndarray:
    """最近邻缩放到 size×size（不引入 cv2 依赖；256→96 这类比例够用）。"""
    h, w = img.shape[:2]
    ys = (np.arange(size) * h / size).astype(int)
    xs = (np.arange(size) * w / size).astype(int)
    return img[ys][:, xs]


class TraceRecorder:
    """接口与上游 RolloutRecorder.record 相同，可直接作为 run_episode 的 recorder 传入。"""

    def __init__(self, stride: int = 4, size: int = 96):
        self.stride = stride
        self.size = size
        self.t = 0
        self.states: list = []
        self.actions: list = []
        self.img_t: list = []
        self.imgs: list = []
        self.wrist: list = []

    def record(self, image, wrist_image, state, action=None, subgoal=None, **_):
        self.states.append(np.asarray(state, np.float32))
        self.actions.append(np.zeros(8, np.float32) if action is None else np.asarray(action, np.float32))
        if self.t % self.stride == 0:
            self.img_t.append(self.t)
            self.imgs.append(_shrink(np.asarray(image), self.size))
            self.wrist.append(_shrink(np.asarray(wrist_image), self.size))
        self.t += 1

    def save(self, path: Path, switches: list, meta: dict) -> None:
        """switches: [(t, task_index, simple_subgoal), ...]；注意 recorder 的第 i 条记录对应环境第 i+1 步之后的观测。"""
        sw = np.array([(int(t), int(k)) for t, k, _ in switches], dtype=np.int32).reshape(-1, 2)
        np.savez_compressed(
            path,
            states=np.stack(self.states) if self.states else np.zeros((0, 8), np.float32),
            actions=np.stack(self.actions) if self.actions else np.zeros((0, 8), np.float32),
            img_t=np.asarray(self.img_t, np.int32),
            images=np.stack(self.imgs) if self.imgs else np.zeros((0, self.size, self.size, 3), np.uint8),
            wrist=np.stack(self.wrist) if self.wrist else np.zeros((0, self.size, self.size, 3), np.uint8),
            switches=sw,
            switch_names=np.array([s for _, _, s in switches]),
            meta=np.array(str(meta)),
        )


def remaining_steps(n_steps: int, switches: np.ndarray, end_step: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """由切换时刻计算每步的子任务序号和剩余步数。

    switches[i] = (t_i, k_i)：从第 t_i 步起处于子任务 k_i。第 t 步的剩余步数 = 下一次切换的 t - t。
    最后一个子任务没有下一次切换：成功回合用 end_step（成功时刻）作为结束；否则记为 -1（无标签）。
    """
    idx = np.zeros(n_steps, np.int32)
    rem = np.full(n_steps, -1, np.int32)
    for i, (t0, k) in enumerate(switches):
        t1 = switches[i + 1][0] if i + 1 < len(switches) else (end_step if end_step is not None else None)
        a = max(0, int(t0))
        b = n_steps if t1 is None else min(n_steps, int(t1))
        idx[a:b] = k
        if t1 is not None:
            rem[a:b] = int(t1) - np.arange(a, b)
    return idx, rem


class FrameRecorder:
    """画图用：逐步保存主视角原图（uint8），回合结束后存成压缩 npz（第 i 帧 = 第 i+1 步之后的观测）。
    接口与 RolloutRecorder.record 相同；不做视频编码（上游录像器遇到尺寸不一致的帧会抛错，2026-11-25）。"""

    def __init__(self):
        self.frames: list = []

    def record(self, image, **_):
        self.frames.append(np.asarray(image, dtype=np.uint8))

    def save(self, path: Path) -> None:
        np.savez_compressed(path, frames=np.stack(self.frames))
