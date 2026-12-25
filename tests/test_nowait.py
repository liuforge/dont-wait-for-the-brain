"""Tests for the nowait package: equivalence with the paper's code, the scheduler state machine, offline analysis."""
import json
import sys
from concurrent.futures import Future
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nowait import PlanRequest, Scheduler, Subgoal, Tables  # noqa: E402
from nowait import rules  # noqa: E402
from nowait.analyze import analyze, calibrate, quantile, replay  # noqa: E402
from nowait.cli import main  # noqa: E402
from s15.prefetch import LookupPrefetcher  # noqa: E402

T = ROOT / "tables"
HZ = 20


# ---------------------------------------------------------------- equivalence with the paper's rules


def _paper(table_acc, table_now, latency_s, deadline_s, horizon="16", extra_s=0.3):
    return LookupPrefetcher(json.loads((T / "durations.json").read_text()), round(latency_s * HZ), q=0,
                            horizon=horizon, extra_steps_per_subgoal=round(extra_s * HZ),
                            acc_table=json.loads((T / table_acc).read_text()) if table_acc else None,
                            now_table=json.loads((T / table_now).read_text()) if table_now else None,
                            n_table=json.loads((T / "n_tasks.json").read_text()),
                            deadline=round(deadline_s * HZ) if deadline_s else None)


def _tables(acc, now):
    return Tables.from_files(T / "durations.json", T / acc if acc else None, T / now if now else None,
                             T / "n_tasks.json", hz=HZ)


@pytest.mark.parametrize("acc,now", [("acc_8b.json", "now_8b.json"), ("acc_oracle.json", "now_synth.json"),
                                     ("acc_synth_085.json", "now_synth.json")])
@pytest.mark.parametrize("latency", [0.3, 1, 3, 6, 20])
@pytest.mark.parametrize("deadline", [65, 200])
def test_deadline_horizon_matches_paper(acc, now, latency, deadline):
    paper, tab = _paper(acc, now, latency, deadline), _tables(acc, now)
    n = 0
    for task in tab.durations:
        for k in range(0, 9):
            for e in range(0, 400, 7):                  # elapsed steps in the subtask
                for t in (e, e + 300, e + 900):          # steps since the episode started
                    want = paper.horizon(task, k, e, t=t)
                    got, _ = rules.horizon(tab, task, k, e / HZ, t / HZ, latency, mode="deadline", deadline=deadline)
                    assert got == want, (task, k, e, t)
                    n += 1
    assert n > 1000


@pytest.mark.parametrize("latency", [0.3, 1, 3, 6, 20])
def test_duration_horizon_matches_paper(latency):
    paper, tab = _paper(None, None, latency, None, horizon="adaptive"), _tables(None, None)
    for task in tab.durations:
        for k in range(0, 9):
            for e in range(0, 400, 5):
                want = paper.horizon(task, k, e)
                got, _ = rules.horizon(tab, task, k, e / HZ, 0.0, latency, mode="duration", extra_per_subgoal=0.3)
                assert got == want, (task, k, e)


# ---------------------------------------------------------------- scheduler state machine (simulated time)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class SimExecutor:
    """Runs the call immediately but reports it done only after ``delay(fn, args)`` seconds of simulated time."""

    def __init__(self, clock, delay):
        self.clock, self.delay = clock, delay

    def submit(self, fn, *args):
        res, ready = fn(*args), self.clock() + self.delay(fn, args)
        fut = Future()
        fut.set_result(res)
        fut.done = lambda: self.clock() >= ready - 1e-9   # type: ignore[method-assign]
        return fut


PLAN = ["press button", "pick cube", "place cube", "press button"]


def planner(obs, req: PlanRequest):
    return [Subgoal(PLAN[i], {"seen": obs}) for i in range(req.index, min(req.index + req.num, len(PLAN)))]


def grounder(obs, sg):
    return Subgoal(sg.text, {"seen": obs}, sg.index)


def tables_for(task="toy"):
    return Tables(durations={task: {k: (1.6, 2.0, 2.6) for k in range(len(PLAN))}},
                  acc={task: {"1": 1.0, "2": 1.0, "3": 1.0}}, acc_now={"*": {"k0": 1.0, "k1": 1.0, "k2": 1.0}},
                  n_subtasks={task: len(PLAN)})


def run(mode, latency=6.0, dt=0.05, execute=2.0, reground=0.3, **kw):
    """Each subtask takes ``execute`` s of execution once its plan is in force. Returns (finish time, scheduler)."""
    clock = Clock()

    def delay(fn, args):
        if fn is grounder:
            return reground
        return latency + 0.3 * (args[1].num - 1)

    s = Scheduler(planner, tables_for(), "toy", latency=latency, mode=mode, grounder=grounder,
                  extra_per_subgoal=0.3, adapt_latency=False, clock=clock, executor=SimExecutor(clock, delay), **kw)
    s.start(obs=0.0)
    progress = 0.0
    while len(s.done) < len(PLAN) and clock.t < 200:
        done = progress >= execute
        sg = s.step(obs=clock.t, subtask_done=done)
        if done:
            progress = 0.0
        elif sg is not None:
            progress += dt
        clock.t = round(clock.t + dt, 6)
    return clock.t, s


def test_reactive_waits_latency_every_subtask():
    t, s = run("reactive")
    assert len(s.done) == 4
    assert t == pytest.approx(4 * (6.0 + 2.0), abs=0.2)
    assert not any(e["event"] == "request" and e["prefetch"] for e in s.events)


def test_deadline_mode_plans_all_and_regrounds():
    t, s = run("deadline", deadline=65)
    reqs = [e for e in s.events if e["event"] == "request"]
    assert reqs[1]["prefetch"] and reqs[1]["num"] == 3          # perfect lookahead: plan all remaining subgoals
    assert sum(e["event"] == "reground" for e in s.events) == 2  # subgoal 1 arrives late, 2 and 3 come from the cache
    rg = [sg for sg in s.done if sg.index >= 2]
    assert all(sg.data["seen"] > 10 for sg in rg)               # coordinates refreshed on a recent observation
    # 6 s first plan + 2 s; prefetch of 1-3 fires at once, arrives at 12.6 s; then 2 s + 2 x (0.3 s re-ground + 2 s)
    assert t == pytest.approx(19.2, abs=0.1)


def test_prefetch_disabled_when_lookahead_unreliable():
    tab = tables_for()
    tab.acc["toy"] = {"1": 0.4}                                   # lookahead worse than asking later
    assert rules.horizon(tab, "toy", 0, 2.0, 2.0, 6.0, mode="deadline", deadline=200)[0] == 0


def test_watchdog_advances_without_signal():
    clock = Clock()
    s = Scheduler(planner, tables_for(), "toy", latency=0.0, mode="reactive", watchdog=1.5, clock=clock,
                  executor=SimExecutor(clock, lambda fn, a: 0.0))
    s.start(0.0)
    assert s.step(0.0).index == 0
    clock.t = 1.5 * 2.6 + 0.1
    s.step(0.0)
    assert s.done and s.done[0].index == 0


def test_planner_empty_finishes():
    clock = Clock()
    s = Scheduler(lambda o, r: [], tables_for(), "toy", latency=0.0, mode="reactive", clock=clock,
                  executor=SimExecutor(clock, lambda fn, a: 0.0))
    s.start(0.0)
    assert s.step(0.0) is None and s.finished


def test_real_threads_do_not_block():
    import time

    def slow(obs, req):
        time.sleep(0.2)
        return ["go"]

    with Scheduler(slow, tables_for(), "toy", latency=0.2, mode="reactive") as s:
        s.start(None)
        t0 = time.monotonic()
        assert s.step(None) is None and time.monotonic() - t0 < 0.05   # holds instead of blocking
        time.sleep(0.3)
        assert s.step(None).text == "go"


# ---------------------------------------------------------------- offline analysis


def test_quantile_matches_numpy_convention():
    assert quantile([1, 2, 3, 4], 0.5) == 2.5
    assert quantile([0, 10], 0.1) == pytest.approx(1.0)


def test_replay_reactive_and_cached():
    r, p = replay([4.0, 4.0, 4.0], q10=[3.0, 3.0, 3.0], latency=2.0, reground=0.0)
    assert r == 6.0 and p == 2.0          # only the first plan is waited for
    r, p = replay([1.0, 1.0], q10=[1.0, 1.0], latency=5.0)
    assert p == pytest.approx(5.0 + 4.0)  # prefetch fires at once but still arrives 4 s late


def test_analyze_and_cli(tmp_path, capsys):
    eps = [{"task": "a", "durations": [3.0 + 0.1 * i, 2.0, 4.0]} for i in range(10)]
    rows = analyze(eps, [1.0, 6.0])
    assert rows[0].prefetch_pct < rows[0].reactive_pct and rows[1].reactive_pct > rows[0].reactive_pct
    f = tmp_path / "eps.jsonl"
    f.write_text("\n".join(json.dumps(e) for e in eps))
    assert main(["analyze", str(f), "--latency", "3"]) == 0
    assert "removed" in capsys.readouterr().out
    assert main(["calibrate", str(f), "--out", str(tmp_path / "tab")]) == 0
    tab = Tables.from_dir(tmp_path / "tab")
    assert tab.duration("a", 0)[1] == pytest.approx(3.45) and tab.n_subtasks["a"] == 3
    assert calibrate(eps).durations == tab.durations


def test_reground_timeout_adopts_cached_plan():
    t, s = run("deadline", deadline=65, reground=5.0, reground_timeout=1.0)
    adopts = [e for e in s.events if e["event"] == "adopt" and e.get("timeout")]
    assert len(adopts) == 2                                       # both cached adoptions fell back after 1 s
    assert t == pytest.approx(19.2 + 2 * (1.0 - 0.3), abs=0.25)   # 1 s timeout (+1 control step) instead of 0.3 s
