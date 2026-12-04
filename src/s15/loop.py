"""单回合评测循环，加入大脑延迟、等待语义和触发策略。

与 robomme_policy_learning/examples/robomme/eval.py 的 EpisodeEvaluator.eval_each_episode 对齐：
在 `every-chunk + L=0` 下，动作序列、VLA 调用、观测缓冲与原始实现逐步一致（见 tests/test_loop.py）。

本模块不依赖上游代码，环境和 VLA 通过下面两个协议接入：

    env.init_obs() -> {"images", "wrist_images", "states", "task_goal"}
    env.step(action) -> ((img, wrist_img, state), stop: bool, flag: str)
    env.oracle() -> {"task_index": int, "simple": str, "grounded": str}

    vla.reset()
    vla.chunk(ep: EpisodeState, img, wrist_img, state, prompt, subgoal) -> list[action]
"""
from __future__ import annotations

import collections
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import numpy as np

from .brain import DelayedBrain
from .triggers import Ctx, Trigger

WAIT_MODES = ("hold", "continue")


class EpisodeState:
    """与上游 utils.EpisodeState 语义相同（缓冲区 + 动作队列 + 步数）。"""

    def __init__(self) -> None:
        self.image_buffer: list = []
        self.wrist_image_buffer: list = []
        self.state_buffer: list = []
        self.action_plan: collections.deque = collections.deque()
        self.count = 0
        self.exec_start_idx = 0

    def add_observation(self, img, wrist_img, state) -> None:
        self.image_buffer.append(img.copy())
        self.wrist_image_buffer.append(wrist_img.copy())
        self.state_buffer.append(state.copy())

    def clear_buffers(self) -> None:
        self.image_buffer.clear()
        self.wrist_image_buffer.clear()
        self.state_buffer.clear()
        self.exec_start_idx = 0

    def get_current_obs(self):
        return self.image_buffer[-1], self.wrist_image_buffer[-1], self.state_buffer[-1]


def oracle_key(content: Optional[dict]) -> Optional[tuple]:
    if content is None:
        return None
    return (content["task_index"], content["simple"])


@dataclass
class EpisodeLog:
    flag: str = "unknown"
    steps: int = 0
    success_step: Optional[int] = None
    hold_steps: int = 0
    vla_calls: int = 0
    calls: list = field(default_factory=list)      # 每次大脑调用：请求、交付、送达时是否过时
    switches: list = field(default_factory=list)   # 环境真值的子任务切换：(t, task_index, simple)
    prefetch: list = field(default_factory=list)   # 预取请求：发出、送达、结局（adopted/late/obsolete/unused）、采用时是否过时
    t_vla_s: float = 0.0   # 挂钟时间：VLA 推理（含送历史缓冲）
    t_env_s: float = 0.0   # 挂钟时间：环境步进（物理 + 渲染 + 记录）
    planner: list = field(default_factory=list)    # 真实大脑的每次预测：时刻、类型、预测、真值、是否正确
    detections: list = field(default_factory=list) # 完成检测器判定：(t, 判定后的子任务序号 k̂, 此刻真值序号)
    # 时间账本（hold_steps 的分解 + 计算耗时）：等规划器 / 重新定位 / 检测器起疑 / VLA 推理停顿（只在账本模式下计入）
    hold_planner: int = 0
    hold_reground: int = 0
    hold_suspect: int = 0
    hold_vla: int = 0
    t_plan_s: float = 0.0      # 挂钟：规划器 + 定位器（请求、预取）
    t_reground_s: float = 0.0  # 挂钟：采用时重新定位
    t_detect_s: float = 0.0    # 挂钟：完成检测
    ledger: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _horizon(prefetcher, task: str, k: int, elapsed: int, t: int | None = None) -> int:
    """预取器这一步要规划几个子任务（0 = 不触发）。只有 fire() 的预取器视为视野 1。t = 当前步（截止时间感知的视野要用）。"""
    if hasattr(prefetcher, "horizon"):
        try:
            return int(prefetcher.horizon(task, k, elapsed, t=t))
        except TypeError:
            return int(prefetcher.horizon(task, k, elapsed))
    return 1 if prefetcher.fire(task, k, elapsed) else 0


def run_episode(
    env: Any,
    vla: Any,
    brain: DelayedBrain,
    trigger: Trigger,
    wait: str,
    max_steps: int,
    subgoal_field: str = "grounded",
    recorder: Any = None,
    prefetcher: Any = None,
    task: str = "",
    planner: Any = None,
    detector: Any = None,
    grounder: Any = None,
    ledger_freq: Optional[float] = None,
) -> EpisodeLog:
    """prefetcher 为 None 时与原始反应式逻辑完全一致。

    预测性预取（prefetcher 不为 None，需要 env.oracle_next()）：
      - 当前子任务的计划已生效、没有未完成请求、本子任务还没预取过，且 prefetcher.fire(task, k, 已走步数) 为真时，
        按**此刻**的画面请求下一个子任务的计划；
      - 送达时若对应的子任务还没开始，先缓存；子任务一切换就立即换上缓存的计划（不等待）；
      - 送达的计划若已落后于当前子任务则丢弃，由反应式触发补请求。
    """
    assert wait in WAIT_MODES, wait
    log = EpisodeLog(ledger=ledger_freq is not None)
    # 时间账本模式（评审意见 2）：不再注入固定延迟，每次计算的实测挂钟耗时折算成控制步计入仿真时间——
    # 规划器/定位器请求：异步，按实测耗时送达（期间机器人照常执行）；采用时重新定位、VLA 推理：同步，机器人停住相应步数。
    ledger = (lambda sec: int(math.ceil(sec * ledger_freq))) if ledger_freq is not None else None
    vla_ready_t = 0
    vla.reset()

    ep = EpisodeState()
    init = env.init_obs()
    for img, wimg, st in zip(init["images"], init["wrist_images"], init["states"]):
        ep.add_observation(img, wimg, st)
    ep.exec_start_idx = len(ep.image_buffer) - 1
    img, wrist_img, state = ep.get_current_obs()
    prompt = init["task_goal"]
    # 真实大脑（predictor_brain.RealPlanner）：调度仍按环境真值，计划内容换成预测器输出；None 时为 oracle 内容
    if planner is not None:
        planner.start(prompt, init["images"])
    if detector is not None and hasattr(detector, "start_episode"):   # 看画面的检测器（Astra 监视器）
        detector.start_episode(prompt, img, wrist_img)

    active: Optional[dict] = None
    last_action: Optional[np.ndarray] = None
    last_task_index = None
    switch_t = 0
    cache: dict = {}            # 预取送达但对应子任务尚未开始的计划：task_index -> content
    prefetched: set = set()     # 已经为哪些"当前子任务"发过预取
    pending_prefetch = False    # 未完成的请求是否是预取
    pf_rec: dict = {}           # task_index -> 该次预取的日志条目
    # E2c 过时感知：max_wait = 计划在缓存里最多等几步（超过就作废、改为反应式请求）；
    # reground_steps = 从缓存采用时按当前画面刷新坐标所需的步数（期间保持不动），0 = 不刷新
    max_wait = getattr(prefetcher, "max_wait", None)
    reground_steps = int(getattr(prefetcher, "reground_steps", 0) or 0)
    reground_min_age = int(getattr(prefetcher, "reground_min_age", 0) or 0)
    reground_late = bool(getattr(prefetcher, "reground_late", False))   # 评审意见 3.1：晚到的预取计划也刷新坐标
    reground_hold_only = bool(getattr(prefetcher, "reground_hold_only", False))   # E25：只停不刷新（与重新定位等长的停顿）
    reground: Optional[tuple] = None   # (生效时刻, 刷新后的计划)
    # 完成检测器（detector.OnlineDetector）：不再用环境真值判断子任务何时完成。维护"认定的当前子任务" k̂，
    # 只有检测器判定完成才前进；请求、缓存采用、预取时机、是否停下等全部按 k̂。环境真值只用于记录。None 时 sched = 真值。
    k_hat: Optional[int] = None
    switch_t_hat = 0
    seen: dict = {}             # task_index -> 见过的内容（k̂ 落后于真值时用来构造调度键）
    # 检测器的"已走步数"从当前计划**生效**时算起，不从判定时刻算：有延迟时判定后要先停下等 L 步，
    # 训练数据（零延迟）里没有这段等待，把它算进去会让检测器在新子任务一开始就误报（D2 第一次闭环：提前误报 15.5%）
    active_obj, active_since = None, 0

    def believed(orc: dict) -> dict:
        k_env = orc["task_index"]
        if k_hat == k_env:
            return orc
        if k_hat > k_env:
            nxt = env.oracle_next(k_hat - k_env)
            return nxt if nxt is not None else orc
        return seen.get(k_hat, orc)

    def ahead(sched: dict, m: int) -> list:
        if detector is None:
            return env.oracle_ahead(m) if m > 1 else [p for p in [env.oracle_next()] if p is not None]
        off = sched["task_index"] - orc["task_index"]
        return [p for p in (env.oracle_next(off + j) for j in range(1, m + 1)) if p is not None]

    while True:
        t = ep.count
        orc = env.oracle()
        if orc["task_index"] != last_task_index:
            log.switches.append((t, orc["task_index"], orc["simple"]))
            last_task_index = orc["task_index"]
            switch_t = t
        if detector is None:
            sched, sched_switch_t = orc, switch_t
        else:
            seen.setdefault(orc["task_index"], orc)
            if k_hat is None:
                k_hat, switch_t_hat = orc["task_index"], t
            if active is not active_obj:
                active_obj, active_since = active, t
            # 只在"认定的子任务"的计划已在执行时判断它是否完成
            t_det = time.perf_counter()
            fired = (active is not None and reground is None and active["task_index"] == k_hat
                     and detector.check(task, t, active_since, active.get("simple", ""), k=k_hat,
                                        subgoal=active.get(subgoal_field)))
            log.t_detect_s += time.perf_counter() - t_det
            if fired:
                k_hat, switch_t_hat = k_hat + 1, t
                detector.reset()
                log.detections.append((t, k_hat, orc["task_index"]))
            sched = believed(orc)
            seen.setdefault(sched["task_index"], sched)
            sched_switch_t = switch_t_hat

        # 刷新坐标完成：换上按刷新时刻画面给出的计划
        if reground is not None and t >= reground[0]:
            active, reground = reground[1], None
            ep.action_plan.clear()
            if planner is not None:
                planner.on_adopt(active)

        # 预取：子任务刚切换且缓存里有它的计划，立即换上（或按 E2c 规则作废 / 刷新坐标）
        if (prefetcher is not None and reground is None and oracle_key(active) != oracle_key(sched)
                and sched["task_index"] in cache):
            k = sched["task_index"]
            cached = cache.pop(k)
            r = pf_rec.get(k, {})
            waited = t - r.get("t_deliver", t)
            age = t - r.get("t_request", t)
            stale = cached[subgoal_field] != orc[subgoal_field]
            r |= {"sub_request": cached[subgoal_field], "sub_truth_at_adopt": orc[subgoal_field]}   # 画图用：请求时坐标 vs 采用时真值
            if max_wait is not None and waited > max_wait:
                r |= {"outcome": "expired", "t_adopt": None, "waited": waited, "stale": stale}   # 作废：触发器会发反应式请求
            elif reground_steps > 0 and age > reground_min_age:
                t_rg = time.perf_counter()
                if planner is not None:   # 真实大脑：按当前画面再问一次，子目标一致才换坐标
                    fresh = planner.reground(img, cached, t)
                else:
                    fresh = dict(cached) | {subgoal_field: sched[subgoal_field]}   # 保留子目标，坐标换成当前画面的
                    if reground_hold_only:   # E25 因果对照：同样停 reground_steps 步，但坐标保持请求时的（不刷新）
                        fresh = dict(cached)
                    elif grounder is not None:
                        fresh = grounder.apply(img, fresh, subgoal_field, "reground", t)
                dt_rg = time.perf_counter() - t_rg
                log.t_reground_s += dt_rg
                rg_steps = max(1, ledger(dt_rg)) if ledger else reground_steps
                reground = (t + rg_steps, fresh)
                r |= {"outcome": "adopted", "late_by": 0, "t_adopt": t + rg_steps, "waited": waited,
                      "stale": stale, "reground": True, "template_ok": oracle_key(cached) == oracle_key(orc)}
            else:
                active = cached
                ep.action_plan.clear()
                r |= {"outcome": "adopted", "late_by": 0, "t_adopt": t, "waited": waited, "stale": stale,
                      "template_ok": oracle_key(active) == oracle_key(orc)}
                if planner is not None:
                    planner.on_adopt(active)

        ctx = Ctx(t=t, plan_empty=not ep.action_plan, pending=brain.pending is not None,
                  oracle_key=oracle_key(sched), active_key=oracle_key(reground[1] if reground else active))
        if trigger.should_request(ctx) and brain.pending is None:
            t_pl = time.perf_counter()
            content = planner.plan_now(img, sched, t) if planner is not None else dict(sched)
            if grounder is not None and planner is None:   # 真实定位器：按请求时刻的画面给坐标
                content = grounder.apply(img, content, subgoal_field, "request", t)
            dt_pl = time.perf_counter() - t_pl
            log.t_plan_s += dt_pl
            if brain.request(t, content, delay=ledger(dt_pl) if ledger else None):
                pending_prefetch = False

        if (prefetcher is not None and brain.pending is None and active is not None
                and oracle_key(active) == oracle_key(sched) and sched["task_index"] not in prefetched):
            m = _horizon(prefetcher, task, sched["task_index"], t - sched_switch_t, t)
            if m > 0:
                prefetched.add(sched["task_index"])
                plans = ahead(sched, m)
                plans = [p for p in plans if p["task_index"] not in cache]
                t_pl = time.perf_counter()
                if planner is not None and plans:   # 真实大脑：按此刻画面向前展开
                    queued = [cache[k] for k in sorted(cache) if k < plans[0]["task_index"]]
                    plans = planner.rollout(img, plans, active, t, queued=queued)
                elif grounder is not None:
                    plans = [grounder.apply(img, p, subgoal_field, "prefetch", t) for p in plans]
                dt_pl = time.perf_counter() - t_pl
                log.t_plan_s += dt_pl
                extra = (len(plans) - 1) * int(getattr(prefetcher, "extra_steps_per_subgoal", 0))
                if plans and brain.request(t, plans, extra_steps=max(0, extra), delay=ledger(dt_pl) if ledger else None):
                    pending_prefetch = True
                    for p in plans:
                        pf_rec[p["task_index"]] = {"t_request": t, "from_task_index": sched["task_index"], "horizon": len(plans),
                                                   "task_index": p["task_index"], "outcome": "pending"}
                        log.prefetch.append(pf_rec[p["task_index"]])

        ticket = brain.poll(t)
        if ticket is not None:
            was_prefetch, pending_prefetch = pending_prefetch, False
            k_now = sched["task_index"]
            plans = ticket.content if isinstance(ticket.content, list) else [ticket.content]
            log.calls.append({"t_request": ticket.t_request, "t_deliver": t,
                              "task_index": [p["task_index"] for p in plans] if was_prefetch else plans[0]["task_index"],
                              "stale": oracle_key(plans[0]) != oracle_key(orc), "prefetch": was_prefetch})
            for plan in plans:
                k_new = plan["task_index"]
                if was_prefetch and k_new > k_now:
                    cache[k_new] = plan                      # 提前到了：等子任务切换时再用
                    pf_rec[k_new] |= {"t_deliver": t, "outcome": "unused"}
                elif was_prefetch and k_new < k_now:
                    pf_rec[k_new] |= {"t_deliver": t, "outcome": "obsolete"}   # 送达时已落后，丢弃
                elif k_new == k_now or not was_prefetch:
                    if was_prefetch:
                        late_by = t - sched_switch_t   # 子任务切换后又等了几步才送达；0 表示同一步送达，没有等待
                        pf_rec[k_new] |= {"t_deliver": t, "outcome": "late" if late_by > 0 else "adopted", "late_by": late_by,
                                          "t_adopt": t, "stale": plan[subgoal_field] != orc[subgoal_field], "template_ok": True}
                    if (was_prefetch and reground_late and reground_steps > 0 and reground is None
                            and t - ticket.t_request > reground_min_age):
                        # 晚到的预取计划也是按请求时刻的画面生成的：和缓存采用一样，先按当前画面刷新坐标再生效
                        t_rg = time.perf_counter()
                        fresh = planner.reground(img, plan, t) if planner is not None \
                            else dict(plan) | {subgoal_field: sched[subgoal_field]}
                        if grounder is not None and planner is None:
                            fresh = grounder.apply(img, fresh, subgoal_field, "reground_late", t)
                        dt_rg = time.perf_counter() - t_rg
                        log.t_reground_s += dt_rg
                        rg_steps = max(1, ledger(dt_rg)) if ledger else reground_steps
                        reground = (t + rg_steps, fresh)
                        pf_rec[k_new] |= {"t_adopt": t + rg_steps, "reground": True}
                        continue
                    if active is not None and ep.action_plan:
                        ep.action_plan.clear()  # 新计划立即生效，丢掉旧子目标下剩余的动作
                    active = plan
                    if planner is not None:
                        planner.on_adopt(active)

        mismatch = prefetcher is not None and oracle_key(active) != oracle_key(sched)
        waiting = active is None or reground is not None or \
            (wait == "hold" and ((brain.pending is not None and not pending_prefetch) or mismatch)) or \
            (detector is not None and getattr(detector, "suspect", False))   # 检测器起疑：先停下等下一次判断
        hold_action = last_action if last_action is not None else np.asarray(state, dtype=np.float32).copy()
        if waiting:
            # pd_joint_pos 是绝对关节目标：重复上一个动作即保持不动；还没动过时用当前状态
            ep.action_plan.clear()
            action = hold_action
            log.hold_steps += 1
            if reground is not None:
                log.hold_reground += 1
            elif detector is not None and getattr(detector, "suspect", False):
                log.hold_suspect += 1
            else:
                log.hold_planner += 1
        elif ledger and t < vla_ready_t:
            action = hold_action          # 账本模式：VLA 还在推理，机器人停住（不清空已算好的动作块）
            log.hold_steps += 1
            log.hold_vla += 1
        else:
            if not ep.action_plan:
                t0 = time.perf_counter()
                chunk = vla.chunk(ep, img, wrist_img, state, prompt, active[subgoal_field])
                dt_vla = time.perf_counter() - t0
                log.t_vla_s += dt_vla
                log.vla_calls += 1
                ep.action_plan.extend(chunk)
                ep.clear_buffers()
                if ledger:
                    vla_ready_t = t + ledger(dt_vla)
            if ledger and t < vla_ready_t:
                action = hold_action
                log.hold_steps += 1
                log.hold_vla += 1
            else:
                action = ep.action_plan.popleft()

        t0 = time.perf_counter()
        obs, stop, flag = env.step(action)
        log.t_env_s += time.perf_counter() - t0
        ep.count += 1
        last_action = np.asarray(action).copy()
        log.flag = flag

        if flag == "success" and log.success_step is None:
            log.success_step = ep.count
        if ep.count > max_steps:
            log.flag = "timeout"
            break
        if obs[0] is None:  # 环境内部异常
            break

        img, wrist_img, state = obs
        ep.add_observation(img, wrist_img, state)
        if detector is not None:
            detector.observe(state, action)
            if hasattr(detector, "observe_obs"):
                detector.observe_obs(img, wrist_img)
        if planner is not None and hasattr(planner, "observe"):
            planner.observe(img, ep.count)   # 规划器自己的画面历史（VLA 的缓冲区每次推理后会清空）
        if recorder is not None:
            recorder.record(image=img.copy(), wrist_image=wrist_img.copy(), state=state.copy(),
                            action=np.asarray(action).copy(),
                            subgoal=None if active is None else active[subgoal_field])
        if stop:
            break

    log.steps = ep.count
    if planner is not None:
        log.planner = list(planner.log)
    return log
