"""Decision rules of the paper, as pure functions of the tables and the current timing (seconds).

These reproduce ``s15.prefetch.LookupPrefetcher`` (the code behind the paper's results); tests/test_dontwait.py checks
that both give the same decisions on the released tables.
"""
from __future__ import annotations

import math

from .tables import Tables

EPS = 1e-9          # tolerance for comparisons of converted times
MAX_HORIZON = 64


def should_request(tables: Tables, task: str, k: int, elapsed: float, latency: float,
                   q: int = 0, margin: float = 0.0) -> bool:
    """Eq. 1: request the next plan once subtask k could end (q10 of its duration) before a request issued now returns.

    ``elapsed`` is the time since subtask k started (including any wait for its plan). Unknown (task, k): never fires,
    i.e. the scheduler falls back to reactive requests.
    """
    d = tables.duration(task, k)
    return d is not None and d[q] - elapsed <= latency + margin + EPS


def duration_horizon(tables: Tables, task: str, k: int, elapsed: float, latency: float,
                     extra_per_subgoal: float = 0.0) -> int:
    """PR-duration: plan the subtasks expected to start before a following request could return (at least one)."""
    qs = tables.durations.get(task, {})
    start = qs.get(int(k), (0.0, 0.0, 0.0))[1] - elapsed     # expected start of subtask k+1, relative to now
    m = 1
    while True:
        dur = qs.get(int(k) + m)
        nxt = start + (dur[1] if dur is not None else math.inf)
        if qs.get(int(k) + m + 1) is None or nxt >= 2 * latency + m * extra_per_subgoal - EPS:
            return m
        start = nxt
        m += 1


def p_on_time(tables: Tables, task: str, k: int, elapsed: float, t: float, latency: float, deadline: float,
              sigma_floor: float = 0.05) -> float:
    """Probability that the reactive scheduler (wait L before each remaining subtask) finishes by ``deadline``.

    ``t`` is the time since the episode started. Normal approximation from the duration quantiles; ``sigma_floor``
    (one control step at 20 Hz in the paper) keeps the ratio finite.
    """
    qs = tables.durations.get(task, {})
    n_rem = max(int(tables.n_subtasks.get(task, len(qs))) - int(k) - 1, 0)
    cur = qs.get(int(k), (0.0, 0.0, 0.0))
    mu, var = max(cur[1] - elapsed, 0.0), ((cur[2] - cur[0]) / 2.563) ** 2
    for kk in range(int(k) + 1, int(k) + 1 + n_rem):
        d = qs.get(kk)
        if d is not None:
            mu += d[1]
            var += ((d[2] - d[0]) / 2.563) ** 2
    slack = deadline - t - mu - n_rem * latency
    if abs(slack) < EPS:          # exact ties (common with step-quantized logs) must not flip on float error
        slack = 0.0
    return 0.5 * (1.0 + math.erf(slack / (math.sqrt(var) + sigma_floor) / math.sqrt(2.0)))


def deadline_horizon(tables: Tables, task: str, k: int, elapsed: float, t: float, latency: float, deadline: float,
                     tau_low: float = 0.5, p_switch: float = 0.5, sigma_floor: float = 0.05) -> tuple[int, dict]:
    """Eq. 2 (PR-deadline): how many subgoals to request ahead, and the decision record.

    If waiting fits the deadline (P_on >= p_switch), plan only depths the planner knows now at least as well as it would
    later, a(k, j) >= a_now(k+j); otherwise plan depths at least as likely right as min(tau_low, a_now(k+j)).
    """
    p0 = p_on_time(tables, task, k, elapsed, t, latency, deadline, sigma_floor)
    acc_first = p0 >= p_switch
    j = 0
    while j < MAX_HORIZON:
        a = tables.lookahead_acc(task, k, j + 1)
        now = tables.now_acc(task, k + j + 1)
        bar = now if acc_first else min(tau_low, now)
        if a <= 0 or a < bar:
            break
        j += 1
    return j, {"k": int(k), "p_on_time": round(p0, 3), "mode": "accuracy" if acc_first else "time", "J": j}


def horizon(tables: Tables, task: str, k: int, elapsed: float, t: float, latency: float, *,
            mode: str = "deadline", deadline: float | None = None, extra_per_subgoal: float = 0.0,
            fixed: int = 1, max_horizon: int = 16) -> tuple[int, dict | None]:
    """Number of subgoals to request now (0 = do not prefetch yet).

    mode: "deadline" (PR-deadline, Eq. 2; needs accuracy tables and a deadline), "duration" (PR-duration), "fixed".
    max_horizon caps PR-deadline's request (16 in the paper, i.e. all remaining subtasks of the benchmark tasks).
    """
    if not should_request(tables, task, k, elapsed, latency):
        return 0, None
    if mode == "fixed":
        return fixed, None
    m = duration_horizon(tables, task, k, elapsed, latency, extra_per_subgoal) if mode == "duration" else max_horizon
    if mode == "deadline":
        if deadline is None:
            raise ValueError("mode='deadline' needs a deadline")
        j, rec = deadline_horizon(tables, task, k, elapsed, t, latency, deadline)
        return min(m, j), rec
    if mode != "duration":
        raise ValueError(f"unknown mode {mode!r}")
    return m, None
