import json
"""本地单元测试：假环境 + 假 VLA，不依赖上游代码。运行：.venv/bin/python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from s15.brain import DelayedBrain, LatencyModel  # noqa: E402
from s15.loop import EpisodeState, run_episode  # noqa: E402
from s15.triggers import EveryChunk, OnDoneOracle, Periodic  # noqa: E402


class FakeEnv:
    """子任务 i 在累计执行了 durations[i] 个"非保持"动作后完成；保持动作（与上一动作相同）不推进进度。"""

    def __init__(self, durations=(20, 30, 25), deadline=None):
        self.durations = list(durations)
        self.deadline = deadline  # 若设置：超过该步仍未完成全部子任务则判失败（模拟时间限制）
        self.t = 0
        self.progress = 0
        self.idx = 0
        self.prev = np.zeros(8, np.float32)  # 初始关节状态；开局"保持"发送的就是它，不算移动
        self.actions = []

    def init_obs(self):
        o = self._obs()
        return {"images": [o[0]] * 3, "wrist_images": [o[1]] * 3, "states": [o[2]] * 3, "task_goal": "goal"}

    def _obs(self):
        v = np.full((2, 2, 3), self.t % 255, np.uint8)
        return v, v.copy(), np.full(8, float(self.t), np.float32)

    def oracle(self):
        name = f"sub{self.idx}" if self.idx < len(self.durations) else "done"
        return {"task_index": self.idx, "simple": name, "grounded": name + "<1, 2>"}

    def oracle_next(self, offset=1):
        k = self.idx + offset
        if k >= len(self.durations):
            return None
        return {"task_index": k, "simple": f"sub{k}", "grounded": f"sub{k}<1, 2>"}

    def oracle_ahead(self, m):
        return [c for c in (self.oracle_next(j) for j in range(1, m + 1)) if c is not None]

    def step(self, action):
        self.actions.append(np.asarray(action).copy())
        moved = not np.array_equal(action, self.prev)
        self.prev = np.asarray(action).copy()
        self.t += 1
        if moved and self.idx < len(self.durations):
            self.progress += 1
            if self.progress >= self.durations[self.idx]:
                self.idx, self.progress = self.idx + 1, 0
        if self.idx >= len(self.durations):
            return self._obs(), True, "success"
        if self.deadline is not None and self.t >= self.deadline:
            return self._obs(), True, "fail"
        return self._obs(), False, "unknown"


class FakeVLA:
    """动作 = [调用序号, 块内序号, ...]，保证每个动作都不同；记录每次调用看到的子目标和缓冲区长度。"""

    def __init__(self, horizon=16):
        self.horizon = horizon
        self.calls = []

    def reset(self):
        self.calls.clear()

    def chunk(self, ep, img, wrist_img, state, prompt, subgoal):
        n = len(self.calls)
        self.calls.append((subgoal, len(ep.image_buffer), ep.exec_start_idx))
        return [np.array([n, k, 0, 0, 0, 0, 0, 1], np.float32) for k in range(self.horizon)]


def reference_loop(env, vla, max_steps):
    """照抄 eval.py EpisodeEvaluator.eval_each_episode 的控制流（Oracle 子目标、subgoal_keep_period=1）。"""
    vla.reset()
    ep = EpisodeState()
    init = env.init_obs()
    for a, b, c in zip(init["images"], init["wrist_images"], init["states"]):
        ep.add_observation(a, b, c)
    ep.exec_start_idx = len(ep.image_buffer) - 1
    img, wrist, state = ep.get_current_obs()
    flag = "unknown"
    while True:
        if not ep.action_plan:
            subgoal = env.oracle()["grounded"]
            ep.action_plan.extend(vla.chunk(ep, img, wrist, state, init["task_goal"], subgoal))
            ep.clear_buffers()
        action = ep.action_plan.popleft()
        obs, stop, flag = env.step(action)
        ep.count += 1
        if ep.count > max_steps:
            flag = "timeout"
            break
        img, wrist, state = obs
        ep.add_observation(img, wrist, state)
        if stop:
            break
    return flag, ep.count


def run(trigger, latency, wait, durations=(20, 30, 25), deadline=None, max_steps=1300):
    env, vla = FakeEnv(durations, deadline), FakeVLA()
    log = run_episode(env, vla, DelayedBrain(LatencyModel(latency)), trigger, wait, max_steps)
    return log, env, vla


def test_every_chunk_l0_matches_upstream_loop():
    env_r, vla_r = FakeEnv(), FakeVLA()
    flag_r, steps_r = reference_loop(env_r, vla_r, 1300)
    log, env, vla = run(EveryChunk(), 0, "hold")
    assert (log.flag, log.steps) == (flag_r, steps_r)
    assert vla.calls == vla_r.calls  # 子目标、缓冲区长度、exec_start_idx 全部一致
    assert all(np.array_equal(a, b) for a, b in zip(env.actions, env_r.actions))
    assert log.hold_steps == 0


def test_every_chunk_l0_timeout_matches_upstream():
    env_r, vla_r = FakeEnv((500, 500, 500)), FakeVLA()
    flag_r, steps_r = reference_loop(env_r, vla_r, 300)
    log, _, _ = run(EveryChunk(), 0, "hold", durations=(500, 500, 500), max_steps=300)
    assert (log.flag, log.steps) == (flag_r, steps_r) == ("timeout", 301)


def test_hold_adds_latency_per_call_and_keeps_success():
    base, _, _ = run(OnDoneOracle(), 0, "hold")
    log, _, _ = run(OnDoneOracle(), 10, "hold")
    assert base.flag == log.flag == "success"
    n_calls = len(log.calls)
    assert n_calls == 3  # 起始 + 两次子任务切换
    assert log.hold_steps == 10 * n_calls  # 每次请求都原地等满 L 步
    assert log.success_step == base.success_step + 10 * n_calls
    assert not any(c["stale"] for c in log.calls)


def test_hold_turns_into_failure_under_deadline():
    ok, _, _ = run(OnDoneOracle(), 0, "hold", deadline=90)
    late, _, _ = run(OnDoneOracle(), 10, "hold", deadline=90)
    assert ok.flag == "success" and late.flag == "fail"


def test_continue_keeps_executing_old_subgoal():
    log, env, vla = run(OnDoneOracle(), 10, "continue")
    assert log.flag == "success"
    assert log.hold_steps == 10  # 只有开局没有计划时在等
    # 子任务切换后的 10 步内，VLA 仍拿着旧子目标
    seen = [c[0] for c in vla.calls]
    assert seen.index("sub1<1, 2>") > seen.index("sub0<1, 2>")


def test_warm_start_skips_first_delay():
    env, vla = FakeEnv(), FakeVLA()
    log = run_episode(env, vla, DelayedBrain(LatencyModel(10), warm_start=True), OnDoneOracle(), "hold", 1300)
    assert log.calls[0]["t_deliver"] == 0 and log.hold_steps == 10 * (len(log.calls) - 1)


def _run_pf(prefetcher, latency, durations=(40, 60, 50), wait="hold"):
    env, vla = FakeEnv(durations), FakeVLA()
    log = run_episode(env, vla, DelayedBrain(LatencyModel(latency)), OnDoneOracle(), wait, 1300,
                      prefetcher=prefetcher, task="T")
    return log


def test_prefetch_none_equals_reactive():
    base, _, _ = run(OnDoneOracle(), 10, "hold", durations=(40, 60, 50))
    log = _run_pf(None, 10)
    assert (log.flag, log.steps, log.hold_steps) == (base.flag, base.steps, base.hold_steps)


def test_perfect_prefetch_removes_midepisode_wait():
    from s15.prefetch import LookupPrefetcher
    L = 10
    # 完美表：时长就是真实时长 → 剩余 = L 时触发，计划恰好在切换时送达
    pf = LookupPrefetcher({"T": {"0": [40, 40, 40], "1": [60, 60, 60], "2": [50, 50, 50]}}, L)
    reactive = _run_pf(None, L)
    log = _run_pf(pf, L)
    assert log.flag == "success"
    assert log.hold_steps <= L + 2                      # 只剩开局那一次等待
    assert reactive.hold_steps == 3 * L
    assert log.success_step <= reactive.success_step - 2 * L + 2
    assert [p["outcome"] for p in log.prefetch] == ["adopted", "adopted"]


def test_prefetch_too_late_falls_back_to_waiting():
    from s15.prefetch import FixedLeadPrefetcher
    L = 30
    log = _run_pf(FixedLeadPrefetcher(lead=35), L)   # 子任务 0 走到第 35 步才请求，送达已晚
    assert log.flag == "success"
    assert log.prefetch[0]["outcome"] in ("late", "adopted")
    assert log.hold_steps > L                           # 开局 L + 中途还要等


def test_subtask_shorter_than_latency():
    from s15.prefetch import FixedLeadPrefetcher
    log = _run_pf(FixedLeadPrefetcher(lead=0), 25, durations=(10, 10, 60))
    assert log.flag == "success"
    assert all(p["outcome"] in ("adopted", "late", "obsolete", "unused", "pending") for p in log.prefetch)


def _short_table(durs):
    return {"T": {str(i): [d, d, d] for i, d in enumerate(durs)}}


def test_multi_subgoal_horizon_beats_single_when_subtasks_short():
    from s15.prefetch import LookupPrefetcher
    durs, L = (60, 15, 15, 15, 15, 60), 30
    single = _run_pf(LookupPrefetcher(_short_table(durs), L, horizon="1"), L, durations=durs)
    multi = _run_pf(LookupPrefetcher(_short_table(durs), L, horizon="3"), L, durations=durs)
    reactive = _run_pf(None, L, durations=durs)
    assert single.flag == multi.flag == reactive.flag == "success"
    assert reactive.hold_steps > single.hold_steps > multi.hold_steps
    assert multi.success_step < single.success_step


def test_extra_decode_latency_is_charged():
    from s15.prefetch import LookupPrefetcher
    durs, L = (60, 15, 15, 15, 15, 60), 30
    free = _run_pf(LookupPrefetcher(_short_table(durs), L, horizon="3", extra_steps_per_subgoal=0), L, durations=durs)
    costly = _run_pf(LookupPrefetcher(_short_table(durs), L, horizon="3", extra_steps_per_subgoal=10), L, durations=durs)
    assert costly.hold_steps >= free.hold_steps


def test_adaptive_horizon_counts_short_subtasks():
    from s15.prefetch import LookupPrefetcher
    pf = LookupPrefetcher(_short_table((60, 15, 15, 15, 15, 60)), 30, horizon="adaptive")
    assert pf.horizon("T", 0, 40) >= 2           # 送达前预计会开始不止一个子任务
    assert pf.horizon("T", 0, 0) == 0            # 还早，不触发
    pf2 = LookupPrefetcher(_short_table((60, 100, 100)), 30, horizon="adaptive")
    assert pf2.horizon("T", 0, 40) == 1


def test_brain_single_pending_and_delivery_time():
    b = DelayedBrain(LatencyModel(5))
    assert b.request(0, "a") and not b.request(1, "b")
    assert b.poll(4) is None
    tk = b.poll(5)
    assert tk.content == "a" and tk.t_deliver == 5 and b.pending is None


def test_latency_from_seconds_and_lognormal_median():
    assert LatencyModel.from_seconds(3, 20).steps == 60
    lm = LatencyModel(60, "lognormal", 0.5)
    import random
    rng = random.Random(0)
    xs = sorted(lm.sample(rng) for _ in range(2001))
    assert 50 <= xs[1000] <= 70


def test_trace_labels_from_switches(tmp_path):
    from s15.trace import TraceRecorder, remaining_steps
    env, vla = FakeEnv((20, 30, 25)), FakeVLA()
    rec = TraceRecorder(stride=4, size=8)
    log = run_episode(env, vla, DelayedBrain(LatencyModel(0)), OnDoneOracle(), "hold", 1300, recorder=rec)
    rec.save(tmp_path / "t.npz", log.switches, {"flag": log.flag})
    d = np.load(tmp_path / "t.npz")
    assert len(d["states"]) == log.steps and d["images"].shape[1:] == (8, 8, 3)
    idx, rem = remaining_steps(log.steps, d["switches"], end_step=log.success_step)
    assert list(d["switches"][:, 1]) == [0, 1, 2]
    t1 = d["switches"][1, 0]
    assert rem[0] == t1 and rem[t1 - 1] == 1 and idx[t1] == 1
    assert rem[log.steps - 1] == 1  # 最后一个子任务以成功时刻结束


def test_periodic_trigger():
    tr = Periodic(48)
    from s15.triggers import Ctx
    fire = [t for t in range(200) if tr.should_request(Ctx(t, True, False, (0, "a"), (0, "a")))]
    assert fire == [0, 48, 96, 144, 192]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


class MovingEnv(FakeEnv):
    """坐标随时间变化的假环境：grounded 里带上生成时刻，用来检查计划是否过时、刷新是否生效。"""

    def oracle(self):
        c = super().oracle()
        return c | {"grounded": f"{c['simple']}<{self.t}>"}

    def oracle_next(self, offset=1):
        c = super().oracle_next(offset)
        return None if c is None else c | {"grounded": f"{c['simple']}<{self.t}>"}


def _run_moving(pf, L, durations):
    env, vla = MovingEnv(durations), FakeVLA()
    log = run_episode(env, vla, DelayedBrain(LatencyModel(L)), OnDoneOracle(), "hold", 3000,
                      prefetcher=pf, task="T")
    return log, env, vla


def test_max_wait_expires_cached_plans_and_falls_back_to_reactive():
    from s15.prefetch import LookupPrefetcher
    durs, L = (60, 15, 15, 15, 15, 60), 30
    free = _run_pf(LookupPrefetcher(_short_table(durs), L, horizon="3"), L, durations=durs)
    capped = _run_pf(LookupPrefetcher(_short_table(durs), L, horizon="3", max_wait=0), L, durations=durs)
    assert free.flag == capped.flag == "success"
    outcomes = [p["outcome"] for p in capped.prefetch]
    assert "expired" in outcomes                        # 在缓存里等过的计划被作废
    assert capped.hold_steps > free.hold_steps          # 作废后改为反应式请求，要多等
    assert all(p.get("waited", 0) == 0 for p in capped.prefetch if p["outcome"] == "adopted")


def test_max_wait_large_changes_nothing():
    from s15.prefetch import LookupPrefetcher
    durs, L = (60, 15, 15, 15, 15, 60), 30
    free = _run_pf(LookupPrefetcher(_short_table(durs), L, horizon="3"), L, durations=durs)
    loose = _run_pf(LookupPrefetcher(_short_table(durs), L, horizon="3", max_wait=10_000), L, durations=durs)
    assert (free.steps, free.hold_steps) == (loose.steps, loose.hold_steps)


def test_reground_refreshes_coordinates_and_charges_hold():
    from s15.prefetch import LookupPrefetcher
    durs, L, R = (60, 15, 15, 15, 15, 60), 30, 5
    plain, _, vla_plain = _run_moving(LookupPrefetcher(_short_table(durs), L, horizon="3"), L, durs)
    regr, env, vla_regr = _run_moving(LookupPrefetcher(_short_table(durs), L, horizon="3", reground_steps=R), L, durs)
    assert plain.flag == regr.flag == "success"
    reg = [p for p in regr.prefetch if p.get("reground")]
    assert reg and all(p["outcome"] == "adopted" for p in reg)
    assert regr.hold_steps >= plain.hold_steps + R * len(reg) - 1   # 每次刷新保持 R 步
    # 不刷新时 VLA 看到的坐标来自请求时刻（早于采用时刻）；刷新后来自采用时刻
    adopt_t = {p["task_index"]: p["t_adopt"] for p in plain.prefetch if p["outcome"] == "adopted"}
    seen_plain = {sg.split("<")[0]: int(sg.split("<")[1][:-1]) for sg, *_ in vla_plain.calls}
    assert any(seen_plain.get(f"sub{k}", t) < t for k, t in adopt_t.items())
    seen_regr = {}
    for sg, *_ in vla_regr.calls:
        seen_regr.setdefault(sg.split("<")[0], int(sg.split("<")[1][:-1]))
    for p in reg:
        assert seen_regr[f"sub{p['task_index']}"] == p["t_adopt"] - R   # 刷新用的是采用（开始刷新）那一刻的画面


def test_max_wait_limits_adaptive_horizon():
    from s15.prefetch import LookupPrefetcher
    table = _short_table((60, 15, 15, 15, 15, 60))
    wide = LookupPrefetcher(table, 30, horizon="adaptive").horizon("T", 0, 40)
    narrow = LookupPrefetcher(table, 30, horizon="adaptive", max_wait=0).horizon("T", 0, 40)
    assert wide >= 2 and 1 <= narrow < wide


def _fake_planner(wrong=False):
    """假预测器：按历史长度预测"第几个子目标"（完美预测器）；坐标 = 请求时刻。wrong=True 时永远答一个不存在的子目标。"""
    from s15.predictor_brain import RealPlanner

    class P(RealPlanner):
        def __init__(self):
            super().__init__(client=None)

        def start(self, task_goal, init_images):
            self.task_goal, self.video_path = task_goal, None
            self.history.clear()

        def _ask(self, img, history, step):
            self.n_calls += 1
            k = "X" if wrong else len(history)
            return {"hist": f"sub{k}<bbox>", "vla": f"sub{k}<{step}, 0>", "bbox": [[step, 0]], "latency_s": 0.0}
    return P()


def test_real_planner_reactive_feeds_predictions_to_vla():
    env, vla = FakeEnv((40, 60, 50)), FakeVLA()
    pl = _fake_planner()
    log = run_episode(env, vla, DelayedBrain(LatencyModel(10)), OnDoneOracle(), "hold", 3000, planner=pl)
    base, _, _ = run(OnDoneOracle(), 10, "hold", durations=(40, 60, 50))
    assert (log.flag, log.steps, log.hold_steps) == (base.flag, base.steps, base.hold_steps)   # 调度不变
    assert {sg.split("<")[0] for sg, *_ in vla.calls} == {"sub0", "sub1", "sub2"}             # VLA 看到的是预测文本
    assert all("," in sg and sg.endswith(", 0>") for sg, *_ in vla.calls)
    assert [h for h, _ in pl.history] == ["sub0<bbox>", "sub1<bbox>", "sub2<bbox>"]
    assert all(e["correct"] for e in log.planner) and [e["kind"] for e in log.planner] == ["now"] * 3


def test_real_planner_rollout_chains_history_and_reground_refreshes():
    from s15.prefetch import LookupPrefetcher
    durs, L, R = (60, 15, 15, 15, 15, 60), 30, 5
    env, vla = FakeEnv(durs), FakeVLA()
    pl = _fake_planner()
    pf = LookupPrefetcher(_short_table(durs), L, horizon="3", reground_steps=R)
    log = run_episode(env, vla, DelayedBrain(LatencyModel(L)), OnDoneOracle(), "hold", 3000,
                      prefetcher=pf, task="T", planner=pl)
    assert log.flag == "success"
    ahead = [e for e in log.planner if e["kind"] == "ahead"]
    assert ahead and all(e["correct"] for e in ahead)          # 同一画面向前展开，历史接得对
    reg = [e for e in log.planner if e["kind"] == "reground"]
    assert reg and all(e["same_subgoal"] for e in reg)
    # 刷新后 VLA 看到的坐标 = 开始刷新的时刻，而不是展开（请求）的时刻
    t_reg = {e["task_index"]: e["t"] for e in reg}
    first_seen = {}
    for sg, *_ in vla.calls:
        first_seen.setdefault(sg.split("<")[0], int(sg.split("<")[1].split(",")[0]))
    assert all(first_seen[f"sub{k}"] == t for k, t in t_reg.items())
    assert len(pl.history) == len(durs)


def test_real_planner_reground_keeps_plan_when_prediction_disagrees():
    pl = _fake_planner(wrong=True)
    pl.start("goal", [])
    cached = {"task_index": 2, "simple": "sub2", "grounded": "sub2<7, 0>", "_hist": "sub2<bbox>", "_bbox": [[7, 0]]}
    out = pl.reground(np.zeros((2, 2, 3), np.uint8), cached, 99)
    assert out == cached and pl.log[-1]["same_subgoal"] is False


def test_vlm_planner_text_from_planner_coords_from_grounder(tmp_path):
    """E3：文字来自规划器（可能错），坐标由 env.ground 在定位那一刻给；采用时刷新只换坐标不换文字。"""
    import json
    from s15.vlm_planner import VLMPlanner
    vocab = tmp_path / "v.json"
    vocab.write_text(json.dumps({"T": ["sub0", "sub1", "sub2", "sub3", "sub4", "sub5"]}))

    class GEnv(FakeEnv):
        def ground(self, name):
            return f"{name}<{self.t}>"

    class P(VLMPlanner):
        def __init__(self, env, wrong_at=()):
            self.env, self.task, self.field = env, "T", "grounded"
            self.voc = json.loads(vocab.read_text())["T"]
            self.history, self.frames, self.log, self.frame_stride = [], [], [], 10
            self.wrong_at = set(wrong_at)

        def _ask(self, img, n, current, step=0):
            k = len(self.history) if current is None else int(current[3:]) + 1
            out = []
            for j in range(n):
                i = k + j
                out.append("sub5" if i in self.wrong_at else f"sub{i}")
            return out

    from s15.prefetch import LookupPrefetcher
    durs, L, R = (60, 15, 15, 15, 15, 60), 30, 5
    env, vla = GEnv(durs), FakeVLA()
    pl = P(env, wrong_at={2})
    pf = LookupPrefetcher(_short_table(durs), L, horizon="3", reground_steps=R)
    log = run_episode(env, vla, DelayedBrain(LatencyModel(L)), OnDoneOracle(), "hold", 3000,
                      prefetcher=pf, task="T", planner=pl)
    assert log.flag == "success"
    wrong = [e for e in log.planner if e.get("correct") is False]
    assert wrong and all(e["task_index"] == 2 and e["pred"] == "sub5" for e in wrong)   # 错的那一步如实记录
    seen = [sg for sg, *_ in vla.calls]
    assert any(sg.startswith("sub5<") for sg in seen)                                  # VLA 真的拿到了错的子目标
    reg = [e for e in log.planner if e["kind"] == "reground"]
    assert reg
    for e in reg:   # 刷新后坐标是刷新时刻的
        assert any(sg == f"{e['pred']}<{e['t']}>" for sg in seen)


def test_delayed_oracle_trigger_continues_old_subgoal_then_switches():
    from s15.triggers import DelayedOracle
    base, _, _ = run(OnDoneOracle(), 0, "continue", durations=(40, 60, 50))
    log, env, vla = run(DelayedOracle(max_delay=24, seed=3), 0, "continue", durations=(40, 60, 50))
    assert log.flag == "success"
    req = [c["t_request"] for c in log.calls]
    sw = [t for t, _, _ in log.switches]
    assert len(req) == len(sw)
    delays = [r - s for r, s in zip(req[1:], sw[1:])]
    assert all(0 <= d <= 24 + 1 for d in delays) and any(d > 0 for d in delays)   # 切换后随机晚 0–24 步才请求
    assert log.hold_steps == 0                                                     # continue：这段时间不停，按旧子目标继续做
    # 同一种子可复现
    log2, _, _ = run(DelayedOracle(max_delay=24, seed=3), 0, "continue", durations=(40, 60, 50))
    assert [c["t_request"] for c in log2.calls] == req


def test_accuracy_aware_horizon_caps_depth_and_falls_back_to_reactive():
    from s15.prefetch import LookupPrefetcher
    table = _short_table((60, 15, 15, 15, 15, 60))
    acc = {"T": {"1": 0.95, "2": 0.85, "3": 0.6}}
    free = LookupPrefetcher(table, 30, horizon="adaptive")
    assert free.horizon("T", 0, 40) >= 3
    assert LookupPrefetcher(table, 30, horizon="adaptive", acc_table=acc, acc_tau=0.9).horizon("T", 0, 40) == 1
    assert LookupPrefetcher(table, 30, horizon="adaptive", acc_table=acc, acc_tau=0.8).horizon("T", 0, 40) == 2
    assert LookupPrefetcher(table, 30, horizon="adaptive", acc_table=acc, acc_tau=0.99).horizon("T", 0, 40) == 0  # 退回反应式
    assert LookupPrefetcher(table, 30, horizon="adaptive", acc_table=acc, acc_tau=0.0).horizon("T", 0, 40) == free.horizon("T", 0, 40)
    durs, L = (60, 15, 15, 15, 15, 60), 30
    reactive = _run_pf(None, L, durations=durs)
    off = _run_pf(LookupPrefetcher(table, L, horizon="adaptive", acc_table=acc, acc_tau=0.99), L, durations=durs)
    assert (off.steps, off.hold_steps) == (reactive.steps, reactive.hold_steps)


class _FakeDetector:
    """测试用：真值切换后 delay 步判定完成（early 不为 None 时改为：子任务开始 early 步后就判定，模拟提前误报）。"""

    def __init__(self, env, delay=0, early=None):
        self.env, self.delay, self.early = env, delay, early
        self.k_seen, self.t_switch = None, None

    def observe(self, state, action):
        pass

    def reset(self):
        pass

    def check(self, task, t, start, name, **kw):
        if self.early is not None:
            return t - start >= self.early
        if self.env.idx != self.k_seen:
            self.k_seen, self.t_switch = self.env.idx, t
        return self.k_seen is not None and t - self.t_switch >= self.delay and self.env.idx > self._believed(start)

    def _believed(self, start):
        return getattr(self, "_b", 0)


def _run_det(det_factory, L=10, durations=(40, 60, 50), prefetcher=None):
    env, vla = FakeEnv(durations), FakeVLA()
    det = det_factory(env)
    log = run_episode(env, vla, DelayedBrain(LatencyModel(L)), OnDoneOracle(), "hold", 3000,
                      prefetcher=prefetcher, task="T", detector=det)
    return log, env, vla, det


def test_detector_delay_postpones_requests():
    class D(_FakeDetector):
        def check(self, task, t, start, name, **kw):   # 真值已越过认定的子任务、且越过了 delay 步才判定
            k_env = self.env.idx
            if k_env != self.k_seen:
                self.k_seen, self.t_switch = k_env, t
            ok = len(log_k) and k_env > log_k[-1] and t - self.t_switch >= self.delay
            if ok:
                log_k.append(log_k[-1] + 1)
            return ok
    log_k = [0]
    log, env, vla, det = _run_det(lambda e: D(e, delay=8))
    assert log.flag == "success"
    sw = [t for t, _, _ in log.switches][1:]
    req = [c["t_request"] for c in log.calls][1:]
    assert len(req) == len(sw) and all(8 <= r - s <= 8 + 4 for r, s in zip(req, sw))   # 每次请求都晚约 delay 步
    assert [k for _, k, _ in log.detections] == [1, 2] and all(k == ke for _, k, ke in log.detections)


def test_detector_early_false_fire_moves_belief_ahead_of_truth():
    log, env, vla, det = _run_det(lambda e: _FakeDetector(e, early=5), durations=(40, 60, 50))
    assert log.detections, "early detector should fire"
    t0, k_hat, k_env = log.detections[0]
    assert k_hat > k_env                         # 认定的子任务跑到了真值前面（提前误报被如实记录）
    assert any(c["task_index"] == k_hat for c in log.calls)   # 并为它请求了计划


def test_detector_with_prefetch_and_reground_runs():
    from s15.prefetch import LookupPrefetcher

    class D(_FakeDetector):
        def check(self, task, t, start, name, **kw):
            k_env = self.env.idx
            if k_env != self.k_seen:
                self.k_seen, self.t_switch = k_env, t
            ok = k_env > kk[-1] and t - self.t_switch >= 4
            if ok:
                kk.append(kk[-1] + 1)
            return ok
    kk = [0]
    durs, L = (60, 15, 15, 15, 15, 60), 30
    pf = LookupPrefetcher(_short_table(durs), L, horizon="adaptive", reground_steps=5)
    log, env, vla, det = _run_det(lambda e: D(e), L=L, durations=durs, prefetcher=pf)
    assert log.flag == "success"
    assert len(log.detections) == len(durs) - 1
    assert any(p["outcome"] == "adopted" for p in log.prefetch)


def test_detector_elapsed_counts_from_plan_adoption_not_detection():
    """有延迟时，判定后要停下等 L 步；检测器的已走步数必须从新计划生效算起，否则会在新子任务一开始就误报。"""
    class ElapsedDetector(_FakeDetector):
        def check(self, task, t, start, name, **kw):   # 只看"已走步数"：≥ 35 就判完成（子任务真实时长 60）
            seen_starts.append((t, start))
            return t - start >= 35
    seen_starts = []
    L = 30
    log, env, vla, det = _run_det(lambda e: ElapsedDetector(e), L=L, durations=(60, 60, 60))
    first = log.detections[0]
    assert first[0] - 0 >= 35 + L - 1                  # 第一个计划在第 L 步才生效，判定不早于生效后 35 步
    for (t, start) in seen_starts:
        assert all(t >= start for _ in [0])
    # 每次判定都发生在对应计划生效 ≥ 35 步之后（start 是生效时刻，不是上一次判定时刻）
    starts_at_fire = [st for (t, st) in seen_starts if any(t == d[0] for d in log.detections)]
    assert all(d[0] - st >= 35 for d, st in zip(log.detections, starts_at_fire))
    adoption_times = [c["t_deliver"] + 1 for c in log.calls]   # 第 t 步送达，下一步起记为生效
    assert all(st in adoption_times for st in starts_at_fire)


def test_detector_watchdog_forces_completion_after_missed_detection():
    import numpy as np
    from s15.detector import OnlineDetector

    class Never:   # 永远判"没完成"的模型
        def predict_proba(self, X):
            return np.array([[1.0, 0.0]] * len(np.atleast_2d(X)))
    det = OnlineDetector(Never(), [], theta=0.9, consec=2, watchdog={"T": {"0": [10, 20, 40], "1": [10, 20, 40]}},
                         watchdog_factor=1.5, watchdog_margin=10)
    env, vla = FakeEnv((40, 60, 50)), FakeVLA()
    log = run_episode(env, vla, DelayedBrain(LatencyModel(10)), OnDoneOracle(), "hold", 3000, task="T", detector=det)
    assert det.forced >= 1 and log.detections                       # 漏检时看门狗兜底，不会卡死
    assert all(t - 10 >= 0 for t, _, _ in log.detections)


def test_detector_suspect_hold_stops_robot_until_confirmed():
    import numpy as np
    from s15.detector import OnlineDetector

    class AfterSwitch:   # 只要状态显示已过真值切换就给高概率（模拟准确但需要连续确认的检测器）
        def __init__(self, env):
            self.env = env
        def predict_proba(self, X):
            p = 0.95 if self.env.idx > kk[-1] else 0.0
            return np.array([[1 - p, p]] * len(np.atleast_2d(X)))
    kk = [0]
    env, vla = FakeEnv((40, 60, 50)), FakeVLA()
    det = OnlineDetector(AfterSwitch(env), [], theta=0.9, consec=2, suspect_hold=True)
    orig = det.check
    def check(*a, **k):
        fired = orig(*a, **k)
        if fired:
            kk.append(kk[-1] + 1)
        return fired
    det.check = check
    base = run_episode(FakeEnv((40, 60, 50)), FakeVLA(), DelayedBrain(LatencyModel(10)), OnDoneOracle(), "hold", 3000, task="T",
                       detector=OnlineDetector(AfterSwitch(env), [], theta=0.9, consec=2, suspect_hold=False))
    log = run_episode(env, vla, DelayedBrain(LatencyModel(10)), OnDoneOracle(), "hold", 3000, task="T", detector=det)
    assert log.flag == "success" and log.detections
    assert log.hold_steps > 0


# ---- Astra 监视器作为完成信号（对比基线） ----
from s15.monitor_detector import MonitorDetector  # noqa: E402


def test_monitor_detector_cadence_and_frames(tmp_path):
    """每 16 步问一次（从计划生效时刻起算）；送 8 帧（当前往前每 3 步，不早于执行开始）+ 生效时刻帧 + 当前腕部图。
    FakeEnv 的画面像素值 = 步数 % 255，读回 PNG 即可核对送了哪几帧。监视器按真值回答（量化到 16 步的理想监视器）。"""
    from PIL import Image
    env, vla = FakeEnv((40, 60, 50)), FakeVLA()
    sent = []

    def client(req):
        vals = [int(np.asarray(Image.open(p))[0, 0, 0]) for p in req["images"]]
        sent.append((req["subgoal"], vals))
        return {"pred": env.idx > det._k, "raw": "true" if env.idx > det._k else "false", "latency_s": 0.01}

    det = MonitorDetector(client, tmpdir=str(tmp_path))
    orig = det.check

    def check(task, t, start, name, k=None, **kw):
        det._k = k
        return orig(task, t, start, name, k=k, **kw)

    det.check = check
    log = run_episode(env, vla, DelayedBrain(LatencyModel(0)), OnDoneOracle(), "hold", 3000, task="T", detector=det)
    assert log.flag == "success"
    calls = det.calls
    assert calls and all(c["t"] > 0 for c in calls)
    # 每次判定都在计划生效后的 16 的整数倍步；判定完成的时刻不早于真值切换
    sw = {k: t for t, k, _ in log.switches}
    for t, k_hat, _ in log.detections:
        assert t >= sw[k_hat]
    first = sent[0][1]
    t0 = calls[0]["t"]
    assert first[:8] == [max(0, t0 - 3 * (7 - i)) % 255 for i in range(8)]
    assert first[9] == t0 % 255                      # 当前腕部图
    assert sent[0][0].endswith("<1, 2>")             # 送的是带坐标的 grounded 子目标
    st = det.stats()
    assert st["calls"] == len(calls) and st["positives"] == len(log.detections) and st["invalid"] == 0


def test_monitor_detector_anchor_is_plan_start(tmp_path):
    det = MonitorDetector(lambda req: {"pred": False, "raw": "false"}, tmpdir=str(tmp_path))
    det.start_episode("g", np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2, 3), np.uint8))
    for t in range(1, 41):
        det.observe_obs(np.full((2, 2, 3), t, np.uint8), np.full((2, 2, 3), t, np.uint8))
    det.check("T", 40, 24, "x")                          # 40 - 24 = 16：要问
    assert len(det.calls) == 1
    assert det.check("T", 41, 24, "x") is False and len(det.calls) == 1   # 不在 16 的整数倍：不问
    assert det.check("T", 24, 24, "x") is False and len(det.calls) == 1   # 刚生效：不问
    ids, anchor = det.frame_ids(24)
    assert ids == [40 - 3 * (7 - i) for i in range(8)] and anchor == 24


def test_monitor_detector_close_removes_images(tmp_path):
    d = tmp_path / "mon"
    d.mkdir()
    det = MonitorDetector(lambda req: {"pred": False, "raw": "false"}, tmpdir=str(d))
    det.start_episode("g", np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2, 3), np.uint8))
    for t in range(1, 17):
        det.observe_obs(np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2, 3), np.uint8))
    det.check("T", 16, 0, "x")
    assert len(list(d.iterdir())) == 10
    det.close()
    assert not d.exists()


def test_monitor_detector_default_tmp_not_in_dev_shm():
    det = MonitorDetector(lambda req: {"pred": False})
    try:
        assert not str(det.tmp).startswith("/dev/shm")
    finally:
        det.close()


def test_reground_late_refreshes_plans_delivered_after_the_switch():
    """评审意见 3.1：子任务比延迟短时，预取计划会在切换之后才到（late）。默认直接生效（坐标来自请求时刻）；
    打开 reground_late 后先按当前画面刷新坐标、保持 R 步再生效。缓存采用的行为不变。"""
    from s15.prefetch import LookupPrefetcher
    durs, L, R = (10, 10, 10, 10, 10, 10), 30, 5       # 子任务远短于延迟：预取必然晚到
    base, _, _ = _run_moving(LookupPrefetcher(_short_table(durs), L, horizon="1", reground_steps=R), L, durs)
    late, _, _ = _run_moving(LookupPrefetcher(_short_table(durs), L, horizon="1", reground_steps=R, reground_late=True), L, durs)
    assert base.flag == late.flag == "success"
    lb = [p for p in base.prefetch if p["outcome"] == "late"]
    ll = [p for p in late.prefetch if p["outcome"] == "late"]
    assert lb and ll
    assert not any(p.get("reground") for p in lb)                 # 默认：晚到的不刷新
    assert all(p.get("reground") for p in ll)                     # 打开后：晚到的都刷新
    assert all(p["t_adopt"] == p["t_deliver"] + R for p in ll)    # 生效推迟 R 步
    assert late.hold_steps > base.hold_steps


# ---- 真实定位器（评审意见 1） ----
from s15.vlm_grounder import VLMGrounder, parse_box  # noqa: E402


def test_vlm_grounder_parses_box_and_converts_to_yx():
    assert parse_box('```json\n[{"bbox_2d": [100, 200, 300, 400], "label": "cube"}]\n```') == [100, 200, 300, 400]
    assert parse_box('{"point_2d": [500, 250]}') == [500, 250, 500, 250]
    assert parse_box("no box here") is None
    g = VLMGrounder(shadow=False)
    assert g.to_yx([100, 200, 300, 400]) == (77, 51)        # 中心 (x 200, y 300)/1000×256 → (y 77, x 51)
    g._ask = lambda img, instr: '{"bbox_2d": [100, 200, 300, 400]}'
    out = g.ground(np.zeros((4, 4, 3), np.uint8), "pick up the red cube at <70, 50> for the first time", "request", 3)
    assert out == "pick up the red cube at <77, 51> for the first time"
    assert g.log[-1]["text"] == "pick up the red cube for the first time" and g.log[-1]["err"] == round(float(np.hypot(7, 1)), 1)
    assert g.ground(None, "put the red cube on the table") == "put the red cube on the table"   # 无坐标：不调用
    s = VLMGrounder(shadow=True)
    s._ask = g._ask
    assert s.ground(np.zeros((4, 4, 3), np.uint8), "press the button at <10, 20>") == "press the button at <10, 20>"
    assert s.log[-1]["yx"] == (77, 51)                       # 影子模式：照常记录，但返回仿真器坐标


def test_loop_routes_request_prefetch_and_reground_through_grounder():
    from s15.prefetch import LookupPrefetcher

    class G:
        def __init__(self):
            self.kinds = []

        def apply(self, img, plan, field, kind, t):
            self.kinds.append(kind)
            return dict(plan) | {field: plan[field] + "|g"}

    durs, L = (60, 15, 15, 15, 15, 60), 30
    g = G()
    env, vla = MovingEnv(durs), FakeVLA()
    log = run_episode(env, vla, DelayedBrain(LatencyModel(L)), OnDoneOracle(), "hold", 3000,
                      prefetcher=LookupPrefetcher(_short_table(durs), L, horizon="3", reground_steps=5), task="T", grounder=g)
    assert log.flag == "success"
    assert {"request", "prefetch", "reground"} <= set(g.kinds)
    assert vla.calls and all(c[0].endswith("|g") for c in vla.calls)   # VLA 只拿到定位器给的坐标


def test_hybrid_detector_asks_monitor_only_when_proprio_suspects():
    from s15.monitor_detector import HybridDetector

    class P:   # 假的本体检测器：按预设序列给分数；第 100 步看门狗到期
        def __init__(self, seq):
            self.seq = dict(seq)

        def score(self, task, t, start, name):
            return self.seq.get(t)

        def watchdog_due(self, task, k, elapsed):
            return elapsed >= 100

        def reset(self):
            pass

    class M:   # 假的监视器：第 2 次被问时才说完成
        def __init__(self):
            self.asked = []

        def ask(self, task, t, start, name, k=None, subgoal=None):
            self.asked.append(t)
            return len(self.asked) >= 2

    m = M()
    h = HybridDetector(P({4: 0.2, 8: 0.6, 12: 0.9, 16: 0.3, 28: 0.7}), m, theta_low=0.5, cooldown=16)
    assert [t for t in range(1, 40) if h.check("T", t, 0, "x", k=0)] == [28]
    assert m.asked == [8, 28]           # 4（低于门槛）不问；8 问了被否认；12/16 在冷却期；28 再问被确认
    assert h.check("T", 120, 0, "x", k=0) and h.forced == 1    # 看门狗到期：不问监视器直接判定


def test_vlm_grounder_v4_mirrors_left_right():
    assert VLMGrounder.mirror_lr("move to the top of the left-side target") == "move to the top of the right-side target"
    assert VLMGrounder.mirror_lr("the right-side target, then left") == "the left-side target, then right"
    assert VLMGrounder.mirror_lr("pick up the cube") == "pick up the cube"
    g = VLMGrounder(prompt="v4")
    sent = {}

    def fake_urlopen(req, timeout=None):   # 截获最终发给模型的请求
        import io as _io
        sent["body"] = json.loads(req.data)
        return _io.BytesIO(json.dumps({"choices": [{"message": {"content": '{"bbox_2d": [0, 0, 10, 10]}'}}]}).encode())
    import urllib.request as ur
    orig, ur.urlopen = ur.urlopen, fake_urlopen
    try:
        g.ground(np.zeros((4, 4, 3), np.uint8), "move to the top of the left-side target at <90, 180> for the first time")
    finally:
        ur.urlopen = orig
    text = sent["body"]["messages"][0]["content"][1]["text"]
    assert "right-side target" in text and "left-side target" not in text and "IMAGE" in text


# ———————— 时间账本模式（评审意见 2）：实测计算耗时计入仿真时间 ————————
class SlowVLA(FakeVLA):
    def __init__(self, sec, horizon=16):
        super().__init__(horizon)
        self.sec = sec

    def chunk(self, *a, **k):
        import time
        time.sleep(self.sec)
        return super().chunk(*a, **k)


class SlowGrounder:
    """假定位器：坐标不变，只花时间。"""
    def __init__(self, sec):
        self.sec = sec

    def apply(self, img, content, field, kind, t):
        import time
        time.sleep(self.sec)
        return dict(content)


def test_ledger_bills_vla_inference_as_hold_without_dropping_chunk():
    env, vla = FakeEnv((20, 30, 25)), SlowVLA(0.03)
    log = run_episode(env, vla, DelayedBrain(LatencyModel(0)), OnDoneOracle(), "hold", 3000, ledger_freq=100)
    assert log.flag == "success" and log.ledger
    assert log.hold_vla >= 3 * log.vla_calls            # 每次推理 ≥ 0.03 s × 100 Hz = 3 步
    base, _, vla0 = run(OnDoneOracle(), 0, "hold")
    assert log.vla_calls == base.vla_calls               # 停顿不丢弃已算好的动作块：VLA 调用次数不变
    assert log.steps >= base.steps + log.hold_vla


def test_ledger_delivers_plans_after_measured_compute_time():
    env, vla = FakeEnv((20, 30, 25)), FakeVLA()
    log = run_episode(env, vla, DelayedBrain(LatencyModel(0)), OnDoneOracle(), "hold", 3000,
                      grounder=SlowGrounder(0.05), ledger_freq=100)
    assert log.flag == "success"
    mid = [c for c in log.calls if c["t_request"] > 0]
    assert mid and all(c["t_deliver"] - c["t_request"] >= 5 for c in mid)   # 0.05 s × 100 Hz
    assert log.hold_planner >= 5 * len(mid) and log.t_plan_s >= 0.05 * len(log.calls)
    assert log.hold_steps == log.hold_planner + log.hold_reground + log.hold_suspect + log.hold_vla


def test_ledger_off_changes_nothing():
    a, _, _ = run(OnDoneOracle(), 10, "hold")
    env, vla = FakeEnv((20, 30, 25)), FakeVLA()
    b = run_episode(env, vla, DelayedBrain(LatencyModel(10)), OnDoneOracle(), "hold", 1300, ledger_freq=None)
    assert (a.steps, a.hold_steps, a.vla_calls, a.success_step) == (b.steps, b.hold_steps, b.vla_calls, b.success_step)
    assert b.hold_vla == 0 and not b.ledger


def test_vlm_planner_think_budget_forces_answer():
    """思考到上限仍没结束：补上 </think> 作为 assistant 前缀接着生成回答；想完了就不再调用。"""
    from s15.vlm_planner import VLMPlanner
    P = VLMPlanner.__new__(VLMPlanner)
    P.model, P.system, P.goal, P.history, P.frames, P.think_budget, P.llm = "m", "sys", "g", [], [], 64, []
    P.voc = ["pick up the cube", "put it down"]
    sent = []

    def post(body, replies):
        sent.append(body)
        return replies.pop(0)
    replies = [("long reasoning without end", "length", 64), ("put it down", "stop", 4)]
    P._post = lambda body: post(body, replies)
    img = np.zeros((8, 8, 3), np.uint8)
    assert P._ask(img, 1, None, step=7) == ["put it down"]
    assert len(sent) == 2 and sent[1]["continue_final_message"] and sent[1]["messages"][-1]["content"].endswith("</think>\n\n")
    assert P.llm[-1] | {"sec": 0} == {"t": 7, "n": 1, "think_tokens": 64, "answer_tokens": 4, "forced": True, "finish": "length", "sec": 0}
    sent.clear()
    replies = [("short reasoning</think>\n\npick up the cube", "stop", 20)]
    P._post = lambda body: post(body, replies)
    assert P._ask(img, 1, None, step=9) == ["pick up the cube"] and len(sent) == 1 and not P.llm[-1]["forced"]


def test_knowability_cap_depends_on_request_subtask():
    """按请求时刻分桶的准确率表：第一个子任务里能一次规划到底，信息揭示前则一步也不预取。"""
    from s15.prefetch import LookupPrefetcher
    table = {"T": {"0": [10, 20, 30], "1": [10, 20, 30], "2": [10, 20, 30]}}
    acc = {"Goal": {"k0:1": 1.0, "k0:2": 0.95, "k0:3": 0.9, "k2:1": 0.5},
           "Reveal": {"k0:1": 0.3, "k1:1": 0.95, "k1:2": 0.9},
           "Depth": {"1": 0.9, "2": 0.7}}
    p = LookupPrefetcher(table, latency_steps=100, horizon="16", acc_table=acc, acc_tau=0.85)
    assert p.acc_cap("Goal", 0) == 3 and p.acc_cap("Goal", 2) == 0 and p.acc_cap("Goal", 5) == 0
    assert p.acc_cap("Reveal", 0) == 0 and p.acc_cap("Reveal", 1) == 2
    assert p.acc_cap("Depth", 0) == 1 and p.acc_cap("Depth", 3) == 1      # 只按深度的旧表不受影响
    assert LookupPrefetcher(table, latency_steps=100, acc_table=acc).acc_cap("Reveal", 0) == 10 ** 6   # τ = 0：不限制


def test_reground_hold_only_pauses_but_keeps_request_time_coordinates():
    """E25 因果对照：只停不刷新——保持步数与重新定位相同，VLA 看到的坐标仍是请求时刻的。"""
    from s15.prefetch import LookupPrefetcher
    durs, L, R = (60, 15, 15, 15, 15, 60), 30, 5
    plain, _, vla_plain = _run_moving(LookupPrefetcher(_short_table(durs), L, horizon="3"), L, durs)
    regr, _, _ = _run_moving(LookupPrefetcher(_short_table(durs), L, horizon="3", reground_steps=R), L, durs)
    hold, _, vla_hold = _run_moving(LookupPrefetcher(_short_table(durs), L, horizon="3", reground_steps=R,
                                                     reground_hold_only=True), L, durs)
    assert hold.flag == "success" and hold.hold_steps == regr.hold_steps   # 停顿与重新定位一样长
    first = lambda calls: {sg.split("<")[0]: int(sg.split("<")[1][:-1]) for sg, *_ in reversed(calls)}
    reg = {p["task_index"]: p for p in hold.prefetch if p.get("reground")}
    assert reg
    seen = first(vla_hold.calls)
    for k, p in reg.items():
        assert seen[f"sub{k}"] == p["t_request"]                          # 坐标没换：仍是请求时刻


def test_noise_grounder_is_reproducible_and_bounded():
    from s15.vlm_grounder import NoiseGrounder
    g1, g2 = NoiseGrounder(10, key=(42, "T", 3)), NoiseGrounder(10, key=(42, "T", 3))
    a = [g1.ground(None, "pick up the cube at <100, 120>") for _ in range(50)]
    b = [g2.ground(None, "pick up the cube at <100, 120>") for _ in range(50)]
    assert a == b and len(set(a)) > 10
    errs = [e["err"] for e in g1.log]
    assert 6 < float(np.median(errs)) < 18                                  # 各轴 σ=10 → 径向中位约 11.8
    assert g1.ground(None, "put it on the table") == "put it on the table"   # 没坐标的原样返回
    assert NoiseGrounder(0).ground(None, "x at <1, 2>") == "x at <1, 2>"
    edge = NoiseGrounder(500, key=(1,)).ground(None, "x at <0, 255>")
    y, x = (int(v) for v in edge.split("<")[1].rstrip(">").split(","))
    assert 0 <= y <= 255 and 0 <= x <= 255


class GroundEnv(FakeEnv):
    def ground(self, name):
        return f"{name}<1, 2>"


def test_synth_planner_accuracy_decays_with_lookahead_and_is_shared_across_schedulers():
    from s15.prefetch import LookupPrefetcher
    from s15.synth_planner import SynthPlanner
    durs, L = (60, 15, 15, 15, 15, 60), 30
    voc = [f"sub{i}" for i in range(6)]
    # p=1, decay=1：与神谕文字相同
    env, vla = GroundEnv(durs), FakeVLA()
    pl = SynthPlanner(env, "T", 0, voc=voc)
    log = run_episode(env, vla, DelayedBrain(LatencyModel(L)), OnDoneOracle(), "hold", 3000,
                      prefetcher=LookupPrefetcher(_short_table(durs), L, horizon="16"), task="T", planner=pl)
    assert log.flag == "success" and all(e["correct"] for e in log.planner if "correct" in e)
    ahead = [e for e in log.planner if e["kind"] == "ahead"]
    assert ahead and max(e["depth"] for e in ahead) >= 3                    # 一次向前规划多个，深度 = 真实向前距离
    # 准确率随深度衰减；同一 (回合, 子任务) 的 u 共用：深度更近时只会更对
    many = [SynthPlanner(None, "T", ep, decay=0.7, voc=voc) for ep in range(400)]
    slot = {"task_index": 2, "simple": "sub2"}
    rate = lambda d: np.mean([p._name(slot, d) == "sub2" for p in many])
    assert rate(0) == 1.0 and abs(rate(1) - 0.7) < 0.08 and abs(rate(3) - 0.343) < 0.08
    assert all(p._name(slot, 1) == "sub2" for p in many if p._name(slot, 3) == "sub2")
    wrong = [p._name(slot, 5) for p in many if p._name(slot, 5) != "sub2"]
    assert wrong and set(wrong) <= set(voc) - {"sub2"}
    # p < 1：当场请求也会错（反应式同样受影响）
    low = [SynthPlanner(None, "T", ep, p=0.6, voc=voc) for ep in range(400)]
    assert abs(np.mean([p._name(slot, 0) == "sub2" for p in low]) - 0.6) < 0.08


def test_deadline_cap_accuracy_first_with_slack_time_first_without():
    """截止时间感知的相对可知性：时限宽裕时只提前规划不比到时再问差的深度；时限紧时规划到 a ≥ 0.5。"""
    from s15.prefetch import LookupPrefetcher
    table = {"T": {str(k): [40, 50, 60] for k in range(6)}}
    acc = {"T": {"k0:1": 1.0, "k0:2": 0.9, "k0:3": 0.6, "k0:4": 0.4}}
    now = {"T": {"k0": 1.0, "k1": 0.95, "k2": 0.8}}
    mk = lambda dl: LookupPrefetcher(table, 30, horizon="16", acc_table=acc, now_table=now, n_table={"T": 6}, deadline=dl)
    loose, tight = mk(100000), mk(300)
    assert loose.p_on_time("T", 0, 0, 0) > 0.99 and tight.p_on_time("T", 0, 0, 0) < 0.01
    # 宽裕：j=1 1.0 ≥ a_now(k1)=0.95；j=2 0.9 ≥ a_now(k2)=0.8；j=3 0.6 < 0.8 → 2
    assert loose.horizon("T", 0, 45, t=45) == 2 and loose.decisions[-1]["mode"] == "accuracy"
    # 紧：a ≥ 0.5 → 3
    assert tight.horizon("T", 0, 45, t=45) == 3 and tight.decisions[-1]["mode"] == "time"
    # 到时再问也不准（a_now 低）时，宽裕下也会提前规划
    low = LookupPrefetcher(table, 30, horizon="16", acc_table={"T": {"k2:1": 0.3}}, now_table={"T": {"k2": 0.2}},
                           n_table={"T": 6}, deadline=100000)
    assert low.horizon("T", 3, 45, t=500) == 1
    # 不给时限时与原来的 τ 规则相同
    assert LookupPrefetcher(table, 30, horizon="16", acc_table=acc, acc_tau=0.85).horizon("T", 0, 45) == 2


def test_deadline_cap_runs_in_loop_and_logs_decisions():
    from s15.prefetch import LookupPrefetcher
    durs, L = (60, 15, 15, 15, 15, 60), 30
    pf = LookupPrefetcher(_short_table(durs), L, horizon="16", acc_table={"T": {str(j): 1.0 for j in range(1, 9)}},
                          now_table={"*": {"k0": 1.0, "k1": 1.0, "k2": 1.0}}, n_table={"T": len(durs)}, deadline=100000)
    log = _run_pf(pf, L, durations=durs)
    assert log.flag == "success" and pf.decisions and all(d["mode"] == "accuracy" for d in pf.decisions)
