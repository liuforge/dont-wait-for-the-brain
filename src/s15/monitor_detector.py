"""对比基线：用 Astra-on-RoboMME 的完成监视器（scripts/serve_monitor.py）判定子任务完成，接口同 detector.OnlineDetector。

按上游协议：每个动作块（16 步）判断一次，从当前计划生效时刻起算；一次判"完成"即切换（上游只有 StopCube 有冷却，
本文的 7 个任务不涉及）；推理期间仿真暂停，不占环境步数（与上游一致），推理耗时单独记录。
上游 ButtonUnmaskSwap 第二个按钮的完成还要经 GPT 复核，这里没有 API，去掉复核，只用监视器。
输入：8 帧前视图（当前帧往前每 3 步一帧，不早于执行开始）+ 计划生效时刻的前视图 + 当前腕部图。
"""
import json
import os
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np


def http_client(port: int, host: str = "127.0.0.1", timeout: float = 120.0):
    url = f"http://{host}:{port}/monitor"

    def call(req: dict) -> dict:
        data = json.dumps(req).encode()
        for attempt in range(3):
            try:
                r = urllib.request.urlopen(urllib.request.Request(url, data, {"Content-Type": "application/json"}),
                                           timeout=timeout)
                out = json.loads(r.read())
                if "error" in out:
                    raise RuntimeError(f"monitor: {out['error']}")
                return out
            except (OSError, RuntimeError):
                if attempt == 2:
                    raise
                time.sleep(5)
    return call


class MonitorDetector:
    suspect = False   # 没有"起疑即停"：监视器只给 true/false

    def __init__(self, client, period: int = 16, stride: int = 3, tmpdir: str | None = None):
        self.client, self.period, self.stride = client, period, stride
        # 写在 /tmp（磁盘）：容器的 /dev/shm 只有 64 MB，2026-11-24 E11 因每回合残留的图片写满 /dev/shm，仿真报 ENOSPC
        self.tmp = Path(tmpdir or tempfile.mkdtemp(prefix="s15mon_", dir="/tmp"))
        self.goal, self.front, self.wrist = "", [], None
        self.calls: list = []

    @classmethod
    def from_port_base(cls, base: int, **kw) -> "MonitorDetector":
        gpu = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or 0)
        return cls(http_client(base + gpu), **kw)

    # 循环在回合开始时给出任务目标和执行起点的画面，每步之后给出新画面
    def start_episode(self, goal: str, img, wrist) -> None:
        self.goal, self.front, self.wrist = goal, [np.asarray(img)], np.asarray(wrist)

    def observe(self, state, action) -> None:
        pass

    def observe_obs(self, img, wrist) -> None:
        self.front.append(np.asarray(img))
        self.wrist = np.asarray(wrist)

    def reset(self) -> None:
        pass

    def frame_ids(self, start: int) -> tuple[list[int], int]:
        now = len(self.front) - 1
        return [max(0, now - self.stride * (7 - i)) for i in range(8)], min(start, now)

    def check(self, task: str, t: int, start: int, name: str, k: int | None = None, subgoal: str | None = None, **kw) -> bool:
        if t <= start or (t - start) % self.period:
            return False
        return self.ask(task, t, start, name, k=k, subgoal=subgoal)

    def ask(self, task: str, t: int, start: int, name: str, k: int | None = None, subgoal: str | None = None) -> bool:
        """不看节奏、立即问一次监视器（混合检测器按需确认用）。"""
        from PIL import Image
        ids, anchor = self.frame_ids(start)
        paths = []
        for i, frame in enumerate([self.front[j] for j in ids] + [self.front[anchor], self.wrist]):
            p = self.tmp / f"{i}.png"
            Image.fromarray(np.asarray(frame, dtype=np.uint8)).save(p)
            paths.append(str(p))
        t0 = time.perf_counter()
        out = self.client({"task": task, "goal": self.goal, "subgoal": subgoal or name, "images": paths})
        self.calls.append({"t": t, "k": k, "subgoal": subgoal or name, "pred": bool(out["pred"]), "raw": out.get("raw"),
                           "latency_s": out.get("latency_s"), "rtt_s": round(time.perf_counter() - t0, 4)})
        return bool(out["pred"])

    def close(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def stats(self) -> dict:
        lat = [c["latency_s"] for c in self.calls if c.get("latency_s") is not None]
        return {"calls": len(self.calls), "positives": sum(c["pred"] for c in self.calls),
                "latency_s_sum": round(sum(lat), 3), "latency_s_median": float(np.median(lat)) if lat else None,
                "invalid": sum(c.get("raw") not in ("true", "false") for c in self.calls),
                "subgoals": list(dict.fromkeys(c["subgoal"] for c in self.calls))}   # 审计：实际送给监视器的子目标文本


class HybridDetector:
    """本体检测器提名、视觉监视器确认（评审意见 4 的折中方案）。

    本体检测器每 4 步给出完成概率 p；p ≥ theta_low 且不在冷却期时问一次监视器（仿真暂停，同 Astra 协议）：
    监视器说完成 → 判定完成；说没完成 → 冷却 cooldown 步内不再问。看门狗照常（本体检测器的时长上限）。
    这样只在疑似完成时付一次视觉推理，而不是每 16 步一次。
    """
    suspect = False

    def __init__(self, proprio, monitor: "MonitorDetector", theta_low: float = 0.5, cooldown: int = 16):
        self.proprio, self.monitor = proprio, monitor
        self.theta_low, self.cooldown = theta_low, cooldown
        self.block_until = -1
        self.forced = 0

    def start_episode(self, goal, img, wrist) -> None:
        self.monitor.start_episode(goal, img, wrist)

    def observe(self, state, action) -> None:
        self.proprio.observe(state, action)

    def observe_obs(self, img, wrist) -> None:
        self.monitor.observe_obs(img, wrist)

    def reset(self) -> None:
        self.proprio.reset()
        self.block_until = -1

    def check(self, task: str, t: int, start: int, name: str, k: int | None = None, subgoal: str | None = None, **kw) -> bool:
        if k is not None and self.proprio.watchdog_due(task, k, t - start):
            self.forced += 1
            return True
        p = self.proprio.score(task, t, start, name)
        if p is None or p < self.theta_low or t < self.block_until:
            return False
        if self.monitor.ask(task, t, start, name, k=k, subgoal=subgoal):
            return True
        self.block_until = t + self.cooldown
        return False

    def close(self) -> None:
        self.monitor.close()

    def stats(self) -> dict:
        return self.monitor.stats() | {"forced": self.forced}
