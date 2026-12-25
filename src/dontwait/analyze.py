"""Offline estimate of planner waiting from logged subtask durations (no robot needed).

Input: episodes as ``{"task": str, "durations": [seconds per subtask, in order]}``, e.g. from teleoperated or
zero-latency rollouts with subtask labels. For each planner latency L the replay compares

* reactive: request each subgoal when the previous subtask ends and wait L;
* prefetch (Eq. 1): request the next subgoal once the current subtask could end (q10 of its duration) before the
  request returns; one subgoal per request (``horizon="1"``) or all remaining subgoals at once (``horizon="all"``,
  the right choice when lookahead is reliable, e.g. oracle plan text).

Waiting is reported as a percentage of execution time. Plan content is assumed correct: this measures the time tax
only, not errors from planning ahead.
"""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .tables import Tables


def quantile(xs: list[float], q: float) -> float:
    """Linear-interpolation quantile (numpy's default)."""
    s = sorted(xs)
    if not s:
        raise ValueError("empty sample")
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def load_episodes(path: str | Path) -> list[dict]:
    eps = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            e = json.loads(line)
            if "task" not in e or "durations" not in e:
                raise ValueError(f"each line needs 'task' and 'durations': {line[:80]}")
            eps.append({"task": str(e["task"]), "durations": [float(d) for d in e["durations"]]})
    return eps


def calibrate(episodes: Iterable[dict], min_count: int = 3) -> Tables:
    """Duration quantiles (q10, q50, q90) per (task, subtask index) and median subtask count per task."""
    by: dict[str, dict[int, list[float]]] = {}
    counts: dict[str, list[int]] = {}
    for e in episodes:
        counts.setdefault(e["task"], []).append(len(e["durations"]))
        for k, d in enumerate(e["durations"]):
            by.setdefault(e["task"], {}).setdefault(k, []).append(d)
    dur = {t: {k: (quantile(v, 0.1), quantile(v, 0.5), quantile(v, 0.9)) for k, v in ks.items() if len(v) >= min_count}
           for t, ks in by.items()}
    return Tables(durations=dur, n_subtasks={t: float(statistics.median(c)) for t, c in counts.items()})


def replay(durations: list[float], q10: list[float | None], latency: float, horizon: str = "1",
           reground: float = 0.0, extra_per_subgoal: float = 0.0) -> tuple[float, float]:
    """Total waiting (s) of one episode under the reactive and the prefetching scheduler."""
    n = len(durations)
    reactive = n * latency
    # prefetch: s = start of subtask k (previous one finished), a = time its plan is in force
    s, a = 0.0, latency                       # the first plan is always requested reactively
    wait = latency
    arrive_all = None
    for k in range(n - 1):
        end = a + durations[k]                # subtask k ends, k+1 starts
        if horizon == "all":
            if arrive_all is None:            # one request for all remaining subgoals during subtask 0
                fire = a if q10[0] is None else max(a, s + q10[0] - latency)
                arrive_all = fire + latency + extra_per_subgoal * max(n - 2, 0)
            arrival = arrive_all
        else:
            arrival = None if q10[k] is None else max(a, s + q10[k] - latency) + latency
        if arrival is None:                   # no table entry: reactive
            nxt = end + latency
        elif arrival <= end:                  # cached: adopt after re-grounding
            nxt = end + reground
        else:                                 # in flight: adopt on arrival
            nxt = arrival
        wait += nxt - end
        s, a = end, nxt
    return reactive, wait


@dataclass
class Row:
    latency: float
    reactive_pct: float      # waiting as % of execution time
    prefetch_pct: float
    removed_pct: float       # share of the reactive waiting removed
    episodes: int


def analyze(episodes: list[dict], latencies: Iterable[float], horizon: str = "1", reground: float = 0.3,
            extra_per_subgoal: float = 0.3, holdout: bool = True) -> list[Row]:
    """Calibrate q10 on one half of each task's episodes and replay the other half (or all, if holdout=False)."""
    if holdout:
        calib, test = [], []
        seen: dict[str, int] = {}
        for e in episodes:
            i = seen[e["task"]] = seen.get(e["task"], -1) + 1
            (calib if i % 2 == 0 else test).append(e)
        if not test:
            raise ValueError("holdout needs at least two episodes per task; use holdout=False")
    else:
        calib = test = list(episodes)
    tables = calibrate(calib)
    rows = []
    for L in latencies:
        r_sum = p_sum = exec_sum = 0.0
        for e in test:
            q10 = [(tables.duration(e["task"], k) or (None,))[0] for k in range(len(e["durations"]))]
            r, p = replay(e["durations"], q10, L, horizon, reground, extra_per_subgoal)
            r_sum, p_sum, exec_sum = r_sum + r, p_sum + p, exec_sum + sum(e["durations"])
        rows.append(Row(L, 100 * r_sum / exec_sum, 100 * p_sum / exec_sum,
                        100 * (1 - p_sum / r_sum) if r_sum else 0.0, len(test)))
    return rows
