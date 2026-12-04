"""带延迟的大脑：t 时刻请求，t + L 时刻交付请求时刻的内容。

主线用 Oracle 内容（由调用方在请求时传入快照），所以这里不关心内容从哪来，只负责"什么时候到"。
同一时刻最多一个未完成的请求；请求未交付前再次请求会被拒绝（返回 False）。
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass
class Ticket:
    t_request: int
    t_deliver: int
    content: Any


@dataclass
class LatencyModel:
    """延迟模型，单位：环境步。

    - constant：固定 `steps`
    - lognormal：中位数 `steps`，对数标准差 `sigma`（模拟真实大模型调用的长尾）
    """

    steps: int
    kind: str = "constant"
    sigma: float = 0.0

    def sample(self, rng: random.Random) -> int:
        if self.kind == "constant" or self.steps == 0:
            return self.steps
        if self.kind == "lognormal":
            return max(0, round(self.steps * math.exp(rng.gauss(0.0, self.sigma))))
        raise ValueError(f"unknown latency kind: {self.kind}")

    @classmethod
    def from_seconds(cls, seconds: float, control_freq: float, kind: str = "constant", sigma: float = 0.0) -> "LatencyModel":
        return cls(steps=round(seconds * control_freq), kind=kind, sigma=sigma)


@dataclass
class DelayedBrain:
    latency: LatencyModel
    seed: int = 0
    warm_start: bool = False  # True：第一次请求立即交付（开局前已规划好），只测中途调用的延迟
    pending: Optional[Ticket] = None
    history: list[Ticket] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def request(self, t: int, content: Any, extra_steps: int = 0, delay: Optional[int] = None) -> bool:
        """extra_steps：这次请求额外的延迟（如一次规划多个子目标时多出的解码时间）。
        delay：直接给定送达延迟（时间账本模式：= 这次规划/定位实测耗时折算的步数），不再按延迟模型抽样。"""
        if self.pending is not None:
            return False
        if delay is None:
            delay = 0 if (self.warm_start and not self.history) else self.latency.sample(self._rng) + extra_steps
        self.pending = Ticket(t_request=t, t_deliver=t + delay, content=content)
        self.history.append(self.pending)
        return True

    def poll(self, t: int) -> Optional[Ticket]:
        if self.pending is not None and t >= self.pending.t_deliver:
            ticket, self.pending = self.pending, None
            return ticket
        return None

    @property
    def num_calls(self) -> int:
        return len(self.history)
