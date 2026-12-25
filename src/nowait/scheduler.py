"""PR-deadline scheduler between a slow planner and a fast policy (Algorithm 1 of the paper), in wall-clock time.

The planner and the grounder are plain callables; the scheduler runs them in a background executor so that ``step()``
never blocks the control loop. ``step()`` returns the subgoal the policy should execute, or ``None`` while the robot
should hold (no plan for the current subtask yet, or a cached plan is being re-grounded).
"""
from __future__ import annotations

import time
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence, Union

from . import rules
from .tables import Tables


@dataclass
class Subgoal:
    """One planned subgoal. ``data`` holds whatever the policy needs (e.g. target coordinates)."""

    text: str
    data: dict = field(default_factory=dict)
    index: int = -1          # subtask index, assigned by the scheduler


@dataclass
class PlanRequest:
    """What the planner is asked: ``num`` subgoals starting at subtask ``index``.

    Reactive request: ``current`` is None and the planner returns the subgoal to execute now.
    Prefetch request: ``current`` is the subgoal being executed and the planner returns the ``num`` subgoals after it.
    """

    index: int
    num: int
    current: Optional[Subgoal]
    done: list[Subgoal]


Planner = Callable[[Any, PlanRequest], Sequence[Union[Subgoal, str]]]
Grounder = Callable[[Any, Subgoal], Subgoal]


class Scheduler:
    """Request plans before they are needed, plan as far ahead as the tables allow, re-ground cached plans on adoption.

    Args:
        planner: ``planner(obs, request) -> [Subgoal | str, ...]``; an empty list means the task is finished.
        tables: calibration tables (see ``Tables``).
        task: task name used to look up the tables.
        latency: planner latency estimate (s); updated online from measured calls if ``adapt_latency``.
        mode: "deadline" (PR-deadline), "duration" (PR-duration), "fixed" (``fixed`` subgoals ahead) or
            "reactive" (no prefetching: request each subgoal when the previous subtask ends).
        deadline: time budget of the episode (s), required for mode="deadline".
        grounder: ``grounder(obs, subgoal) -> subgoal`` refreshing a cached plan on the current image; None skips it.
        extra_per_subgoal: extra planner time per additional subgoal in one request (s).
        watchdog: if set, treat subtask k as done after ``watchdog * q90`` of its duration (missed completion signals).
        reground_timeout: if set, adopt a cached plan without refreshing it when the grounder takes longer (s); a slow
            VLM grounder otherwise makes the robot hold for its full latency at every switch.
        clock, executor: injectable for testing and simulation.
    """

    def __init__(self, planner: Planner, tables: Tables, task: str, *, latency: float, mode: str = "deadline",
                 deadline: float | None = None, grounder: Grounder | None = None, extra_per_subgoal: float = 0.0,
                 fixed: int = 1, max_horizon: int = 16, adapt_latency: bool = True, latency_ema: float = 0.3,
                 watchdog: float | None = None, reground_timeout: float | None = None, clock: Callable[[], float] = time.monotonic,
                 executor: Executor | None = None):
        if mode not in ("deadline", "duration", "fixed", "reactive"):
            raise ValueError(f"unknown mode {mode!r}")
        if mode == "deadline" and deadline is None:
            raise ValueError("mode='deadline' needs a deadline (s)")
        self.planner, self.grounder, self.tables, self.task = planner, grounder, tables, task
        self.latency, self.mode, self.deadline = float(latency), mode, deadline
        self.extra, self.fixed, self.max_horizon = extra_per_subgoal, fixed, max_horizon
        self.adapt_latency, self.latency_ema, self.watchdog = adapt_latency, latency_ema, watchdog
        self.reground_timeout = reground_timeout
        self.clock = clock
        self._own_executor = executor is None
        self.executor = executor or ThreadPoolExecutor(max_workers=2, thread_name_prefix="nowait")
        self.events: list[dict] = []
        self._reset()

    # ------------------------------------------------------------------ public API

    def start(self, obs: Any) -> None:
        """Begin an episode: issue the first (reactive) request."""
        self._reset()
        self.t0 = self.sub_start = self.clock()
        self._request(obs, 0, 1, current=None)

    def step(self, obs: Any, subtask_done: bool = False) -> Optional[Subgoal]:
        """Advance the scheduler; call once per control step. Returns the subgoal to execute, or None to hold."""
        if self.t0 is None:
            raise RuntimeError("call start(obs) first")
        now = self.clock()
        if self.active is not None and self._regrounding is None:
            if subtask_done or self._watchdog_expired(now):
                self._complete(now, by_watchdog=not subtask_done)
        self._poll_reground(now)
        self._poll_delivery(now)
        if self.active is None and self._regrounding is None and not self.finished:
            if self.k in self.cache:
                self._adopt_cached(obs, now)
            elif self._pending is None:
                self._request(obs, self.k, 1, current=None)            # reactive: nothing cached for this subtask
        if (self.mode != "reactive" and self._pending is None and self.active is not None
                and self.active.index == self.k and self.k not in self._prefetched and not self.finished):
            self._maybe_prefetch(obs, now)
        return self.active

    @property
    def holding(self) -> bool:
        return self.active is None and not self.finished

    def close(self) -> None:
        if self._own_executor:
            self.executor.shutdown(wait=False, cancel_futures=True)

    def __enter__(self) -> "Scheduler":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------ internals

    def _reset(self) -> None:
        self.k = 0
        self.active: Optional[Subgoal] = None
        self.cache: dict[int, Subgoal] = {}
        self.done: list[Subgoal] = []
        self.finished = False
        self.t0: float | None = None
        self.sub_start = 0.0
        self._pending: Optional[tuple[Future, int, int, float, bool]] = None   # future, first index, num, t, prefetch?
        self._regrounding: Optional[tuple[Future, float, Subgoal]] = None
        self._prefetched: set[int] = set()

    def _log(self, event: str, now: float, **kw) -> None:
        self.events.append({"t": round(now - (self.t0 or now), 4), "event": event, "k": self.k} | kw)

    def _watchdog_expired(self, now: float) -> bool:
        if self.watchdog is None:
            return False
        d = self.tables.duration(self.task, self.k)
        return d is not None and now - self.sub_start > self.watchdog * d[2]

    def _complete(self, now: float, by_watchdog: bool) -> None:
        self._log("done", now, watchdog=by_watchdog)
        self.done.append(self.active)
        self.active = None
        self.k += 1
        self.sub_start = now

    def _request(self, obs: Any, first: int, num: int, current: Optional[Subgoal]) -> None:
        req = PlanRequest(index=first, num=num, current=current, done=list(self.done))
        fut = self.executor.submit(self.planner, obs, req)
        now = self.clock()
        self._pending = (fut, first, num, now, current is not None)
        self._log("request", now, first=first, num=num, prefetch=current is not None)

    def _maybe_prefetch(self, obs: Any, now: float) -> None:
        elapsed, t = now - self.sub_start, now - self.t0
        m, rec = rules.horizon(self.tables, self.task, self.k, elapsed, t, self.latency, mode=self.mode,
                               deadline=self.deadline, extra_per_subgoal=self.extra, fixed=self.fixed,
                               max_horizon=self.max_horizon)
        if rec is not None:
            self._log("horizon", now, **rec)
        if m <= 0:
            return
        self._prefetched.add(self.k)
        first = self.k + 1
        while first in self.cache:
            first += 1
        num = self.k + m - first + 1
        if num > 0:
            self._request(obs, first, num, current=self.active)

    def _poll_delivery(self, now: float) -> None:
        if self._pending is None or not self._pending[0].done():
            return
        fut, first, num, t_req, prefetch = self._pending
        self._pending = None
        plans = [p if isinstance(p, Subgoal) else Subgoal(str(p)) for p in fut.result()]
        took = now - t_req
        self._log("deliver", now, first=first, n=len(plans), took=round(took, 4))
        if self.adapt_latency and plans:
            measured = max(0.0, took - self.extra * (len(plans) - 1))
            self.latency += self.latency_ema * (measured - self.latency)
        if not plans and not prefetch:
            self.finished = True                     # the planner has nothing left to do
            self._log("finished", now)
            return
        for i, p in enumerate(plans):
            p.index = first + i
            if p.index > self.k:
                self.cache[p.index] = p              # early: adopt when its subtask starts
            elif p.index == self.k and self.active is None and self._regrounding is None:
                self.active = p                      # reactive answer, or a prefetch that arrived late
                self._log("adopt", now, index=p.index, cached=False)

    def _adopt_cached(self, obs: Any, now: float) -> None:
        plan = self.cache.pop(self.k)
        if self.grounder is None:
            self.active = plan
            self._log("adopt", now, index=plan.index, cached=True)
            return
        self._regrounding = (self.executor.submit(self.grounder, obs, plan), now, plan)
        self._log("reground", now, index=plan.index)

    def _poll_reground(self, now: float) -> None:
        if self._regrounding is None:
            return
        fut, t_start, cached = self._regrounding
        if not fut.done():
            if self.reground_timeout is not None and now - t_start > self.reground_timeout:
                self._regrounding = None             # too slow: go with the cached plan, ignore the late result
                cached.index = self.k
                self.active = cached
                self._log("adopt", now, index=cached.index, cached=True, regrounded=False, timeout=True)
            return
        self._regrounding = None
        plan = fut.result()
        plan.index = self.k
        self.active = plan
        self._log("adopt", now, index=plan.index, cached=True, regrounded=True)
