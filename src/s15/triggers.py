"""触发策略：每一步决定要不要向大脑发请求。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class Ctx:
    t: int
    plan_empty: bool          # VLA 动作队列是否为空（块边界）
    pending: bool             # 是否有未交付的请求
    oracle_key: tuple         # 环境真值：当前子任务的 (序号, 子目标文本)
    active_key: Optional[tuple]  # 当前生效计划对应的 key；还没有计划时为 None


class Trigger:
    name = "base"

    def should_request(self, ctx: Ctx) -> bool:
        raise NotImplementedError


class EveryChunk(Trigger):
    """每个块边界都请求。L = 0 时与 RoboMME 原始评测逐步一致，用于回归测试。"""

    name = "every-chunk"

    def should_request(self, ctx: Ctx) -> bool:
        return ctx.plan_empty and not ctx.pending


class OnDoneOracle(Trigger):
    """环境真值显示子任务已切换（当前计划不再对应当前子任务）时请求：反应式大脑的理想版本。"""

    name = "on-done-oracle"

    def should_request(self, ctx: Ctx) -> bool:
        return not ctx.pending and ctx.active_key != ctx.oracle_key


class Periodic(Trigger):
    """每 period 步请求一次（第 0 步也请求）。"""

    name = "periodic"

    def __init__(self, period: int):
        self.period = period
        self._last: Optional[int] = None

    def should_request(self, ctx: Ctx) -> bool:
        if ctx.pending:
            return False
        if self._last is None or ctx.t - self._last >= self.period:
            self._last = ctx.t
            return True
        return False


class DelayedOracle(Trigger):
    """真值显示子任务已切换后，再随机等 0..max_delay 步才请求（采集完成检测器的训练数据用）。
    配合 wait=continue：这段时间 VLA 继续按旧子目标执行，正是部署时"已完成但还没检测到"的分布。"""

    name = "delayed-oracle"

    def __init__(self, max_delay: int, seed: int = 0):
        import random
        self.max_delay = max_delay
        self.rng = random.Random(seed)
        self._key: Optional[tuple] = None
        self._due: Optional[int] = None

    def should_request(self, ctx: Ctx) -> bool:
        if ctx.active_key is None:          # 开局还没有计划：立即请求
            return not ctx.pending
        if ctx.oracle_key != self._key:     # 新的子任务：抽一个延迟
            self._key, self._due = ctx.oracle_key, ctx.t + self.rng.randint(0, self.max_delay)
        return not ctx.pending and ctx.active_key != ctx.oracle_key and ctx.t >= self._due


def build_trigger(name: str, period: int = 48, seed: int = 0) -> Trigger:
    if name == "every-chunk":
        return EveryChunk()
    if name == "on-done-oracle":
        return OnDoneOracle()
    if name == "periodic":
        return Periodic(period)
    if name == "delayed-oracle":
        return DelayedOracle(period, seed)
    raise ValueError(f"unknown trigger: {name}")
