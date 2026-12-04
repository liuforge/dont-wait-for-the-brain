"""RoboMME 环境和 MME-VLA 客户端的适配层。只在服务器上用（需要上游代码和仿真环境）。

上游代码路径通过环境变量 RPL_EXAMPLES 指定，默认 $S15_ROOT/robomme_policy_learning/examples/robomme。
"""
from __future__ import annotations

import os
import re
import sys
import time

import numpy as np

from . import S15_ROOT

RPL_EXAMPLES = os.environ.get("RPL_EXAMPLES", f"{S15_ROOT}/robomme_policy_learning/examples/robomme")
if RPL_EXAMPLES not in sys.path:
    sys.path.insert(0, RPL_EXAMPLES)

from env_runner import EnvRunner  # noqa: E402  (上游)
from openpi_client import websocket_client_policy  # noqa: E402
from utils import pack_buffer  # noqa: E402  (上游)


# S15_DUMP_FRAMES="<out.npz>:<step>,<step>,..."：只给画图用的单回合重放
# S15_DUMP_FRAMES="<目录>/:every=<n>"：每 n 步把两路画面各存一张 JPEG 到目录（做视频用；不重写整个 npz）
_DUMP = None
if os.environ.get("S15_DUMP_FRAMES"):
    _p, _s = os.environ["S15_DUMP_FRAMES"].rsplit(":", 1)
    _DUMP = (_p, int(_s[6:]) if _s.startswith("every=") else {int(x) for x in _s.split(",") if x})


def _norm_name(s: str) -> str:
    s = re.sub(r"<[^>]*>", " ", (s or "").lower())
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", s).split())


class RoboMMEEnv:
    def __init__(self, task: str, video_dir: str, max_steps: int, dataset: str = "test"):
        self.runner = EnvRunner(task, video_dir, max_steps=max_steps)
        if dataset != "test":  # 上游 EnvRunner 写死了 test；换数据集时替换它的 builder，其余行为不变
            from robomme.env_record_wrapper import BenchmarkEnvBuilder
            self.runner.env_builder = BenchmarkEnvBuilder(env_id=task, dataset=dataset, action_space="joint_angle",
                                                          gui_render=False, max_steps=max_steps)

    @property
    def num_episodes(self) -> int:
        return self.runner.num_episodes

    def make(self, episode_id: int) -> None:
        self.runner.make_env(episode_id)
        self._t, self._frames = 0, {}

    def close(self) -> None:
        self.runner.close_env()

    @property
    def control_freq(self) -> float:
        return float(self.runner.env.unwrapped.control_freq)

    def init_obs(self) -> dict:
        return self.runner.get_init_obs()

    def step(self, action):
        out = self.runner.step(action)
        if _DUMP:   # 画图用（默认关闭）：在指定控制步存人类视角渲染与策略相机画面，不影响仿真
            self._t = getattr(self, "_t", 0) + 1
            path, steps = _DUMP
            if isinstance(steps, int):
                if self._t % steps == 0:
                    from PIL import Image
                    fr = self.runner.env.render()
                    fr = fr.cpu().numpy() if hasattr(fr, "cpu") else np.asarray(fr)
                    os.makedirs(path, exist_ok=True)
                    Image.fromarray((fr[0] if fr.ndim == 4 else fr).astype(np.uint8)).save(
                        os.path.join(path, f"render_{self._t:05d}.jpg"), quality=92)
                    Image.fromarray(np.asarray(out[0][0]).astype(np.uint8)).save(
                        os.path.join(path, f"obs_{self._t:05d}.jpg"), quality=92)
            elif self._t in steps:
                fr = self.runner.env.render()
                fr = fr.cpu().numpy() if hasattr(fr, "cpu") else np.asarray(fr)
                self._frames[f"render_{self._t}"] = (fr[0] if fr.ndim == 4 else fr).astype(np.uint8)
                self._frames[f"obs_{self._t}"] = np.asarray(out[0][0]).astype(np.uint8)
                np.savez_compressed(path, **self._frames)
        return out

    def _color_map_owner(self):
        """评测用的包装链是 FailAware → Demonstration → TimeLimit → OrderEnforcing → 任务环境；
        color_map 在 DemonstrationWrapper 上，segmentation_id_map 在任务环境上。"""
        e = self.runner.env
        while e is not None:
            if "color_map" in getattr(e, "__dict__", {}):
                return e
            e = getattr(e, "env", None)
        raise RuntimeError("wrapper with color_map not found")

    def oracle_ahead(self, m: int) -> list[dict]:
        """一次规划接下来 m 个子任务（k+1 … k+m）：都按**请求时刻**的画面计算坐标。到列表末尾时返回更少。"""
        u = self.runner.env.unwrapped
        k = int(getattr(u, "current_task_index", -1))
        out = []
        for j in range(1, m + 1):
            c = self.oracle_next(offset=j)
            if c is None:
                break
            out.append(c)
        return out

    def oracle_next(self, offset: int = 1) -> dict | None:
        """Oracle 大脑在**此刻**对下一个子任务给出的计划（E2 预测性预取用）。

        GroundSG 的坐标在环境里是"子任务切换那一刻"按当时画面算出并固定的；这里按**请求时刻**的画面、
        下一个子任务的模板和目标物体算，和环境用同一个函数（process_segmentation）。
        物体在请求之后移动（如 Swap 类任务），坐标就会过时——这是真实存在的代价，不在这里抹掉。
        没有下一个子任务时返回 None。
        """
        u = self.runner.env.unwrapped
        k = int(getattr(u, "current_task_index", -1))
        tl = getattr(u, "task_list", None) or []
        if k < 0 or k + offset >= len(tl):
            return None
        return {"task_index": k + offset, "simple": tl[k + offset].get("name", "Unknown"),
                "grounded": self._ground_entry(tl[k + offset])}

    def ground(self, name: str) -> str:
        """真实规划器给出子目标名（已对齐到模板）时，按**此刻**画面给它配坐标（E3 的定位器）。
        在本回合的子任务列表里找同名的条目，优先当前及之后最近的；找不到（规划器编造的子目标）就只给文字。"""
        u = self.runner.env.unwrapped
        k = max(int(getattr(u, "current_task_index", 0)), 0)
        tl = getattr(u, "task_list", None) or []
        key = _norm_name(name)
        idx = [i for i, e in enumerate(tl) if _norm_name(e.get("name", "")) == key]
        if not idx:
            return name
        i = min(idx, key=lambda j: (j < k, abs(j - k)))
        return self._ground_entry(tl[i])

    def _ground_entry(self, entry: dict) -> str:
        from robomme.robomme_env.utils.segmentation_utils import process_segmentation

        u = self.runner.env.unwrapped
        w = self._color_map_owner()
        obs = u.get_obs()
        seg = obs["sensor_data"]["base_camera"]["segmentation"]
        seg = seg.cpu().numpy()[0] if hasattr(seg, "cpu") else np.asarray(seg)[0]
        out = process_segmentation(
            segmentation=seg,
            segmentation_id_map=getattr(u, "segmentation_id_map", None),
            color_map=dict(w.color_map),
            current_segment=entry.get("segment"),
            current_subgoal_segment=entry.get("subgoal_segment"),
            previous_subgoal_segment=None,  # 强制按当前画面重新算坐标
            current_task_name=entry.get("name", "Unknown"),
        )
        filled = out["current_subgoal_segment_filled"]
        template = entry.get("subgoal_segment")
        if template and "<" in template and (filled is None or re.search(r"<\s*>", filled)):
            filled = entry.get("name", "Unknown")  # 目标物体此刻不可见：与环境的退化行为一致，用子任务名
        return filled

    def oracle(self) -> dict:
        info = self.runner.info
        return {
            "task_index": int(getattr(self.runner.env.unwrapped, "current_task_index", -1)),
            "simple": info["simple_subgoal_online"],
            "grounded": info["grounded_subgoal_online"],
        }


class MMEVLA:
    """与 eval.py 的 get_action_chunk 相同：先送历史缓冲，再推理，截取前 exec_horizon 步。"""

    def __init__(self, host: str, port: int, exec_horizon: int = 16, use_history: bool = True):
        self.client = websocket_client_policy.MMEVLAWebsocketClientPolicy(host, port)
        self.exec_horizon = exec_horizon
        self.use_history = use_history

    def reset(self) -> None:
        resp = self.client.reset()
        while not resp.get("reset_finished", False):
            time.sleep(0.1)

    def chunk(self, ep, img, wrist_img, state, prompt, subgoal):
        if self.use_history:
            resp = self.client.add_buffer(pack_buffer(ep.image_buffer, ep.state_buffer, ep.exec_start_idx))
            while not resp.get("add_buffer_finished", False):
                time.sleep(0.1)
        element = {
            "observation/image": img,
            "observation/wrist_image": wrist_img,
            "observation/state": state,
            "prompt": prompt,
        }
        if subgoal is not None:
            element["simple_subgoal"] = subgoal
            element["grounded_subgoal"] = subgoal
        actions = self.client.infer(element)["actions"]
        return list(np.asarray(actions)[: self.exec_horizon])
