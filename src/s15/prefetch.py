"""预取触发器：决定什么时候提前请求下一个子任务的计划。"""
from __future__ import annotations

import json
import math
from pathlib import Path


class LookupPrefetcher:
    """查表：每个 (任务, 子任务序号) 的历史时长分位数（来自训练集轨迹）。

    预测剩余步数 = 时长分位数 − 已走步数；当它 ≤ 延迟 + 余量时触发。
    q 越低越早触发（更少等待、更容易过时）。表里没有的 (任务, 子任务) 不触发，退化为反应式。
    """

    def __init__(self, table: dict, latency_steps: int, q: int = 0, margin: int = 0,
                 horizon: str = "1", extra_steps_per_subgoal: int = 0,
                 max_wait: int | None = None, reground_steps: int = 0, reground_min_age: int = 0, reground_late: bool = False,
                 reground_hold_only: bool = False, acc_table: dict | None = None, acc_tau: float = 0.0,
                 now_table: dict | None = None, n_table: dict | None = None, deadline: int | None = None,
                 tau_low: float = 0.5, p_switch: float = 0.5):
        self.table = table              # {task: {str(k): [q10, q50, q90]}}
        self.L = latency_steps
        self.q = q
        self.margin = margin
        self.horizon_mode = horizon     # "1"/"2"/"3"：固定规划几个；"adaptive"：覆盖预计在送达前开始的子任务
        self.extra_steps_per_subgoal = extra_steps_per_subgoal  # 每多规划一个子目标多出的延迟（步），实测得到
        self.max_wait = max_wait                # E2c：计划送达后在缓存里最多等几步；自适应视野也不再覆盖更远的子任务
        self.reground_steps = reground_steps    # E2c：从缓存采用时刷新坐标的耗时（步）
        self.reground_min_age = reground_min_age
        self.reground_late = reground_late      # 切换后才送达的预取计划是否也刷新坐标
        self.reground_hold_only = reground_hold_only   # E25 因果对照：采用时照样停 reground_steps 步，但不刷新坐标
        # 方案 B：准确率感知的规划视野。acc_table[task][str(j)] = 验证集闭环里向前第 j 个子目标规划正确的比例；
        # 只向前规划到"1..j 全部 ≥ τ"的最大 j；第 1 个都不到 τ 就不预取（退回反应式）。τ = 0 时与原来完全相同。
        self.acc_table = acc_table or {}
        self.acc_tau = acc_tau
        # 截止时间感知的相对可知性（acc_mode = deadline）：now_table[task]["k{0|1|2}"] = 验证集上在第 k 个子任务"当场请求"的准确率；
        # n_table[task] = 训练集里子任务个数的中位数；deadline = 部署要求的完成时限（步）。见 deadline_cap。
        self.now_table = now_table
        self.n_table = n_table or {}
        self.deadline = deadline
        self.tau_low, self.p_switch = tau_low, p_switch
        self.decisions: list[dict] = []

    @classmethod
    def load(cls, path: str | Path, latency_steps: int, q: int = 0, margin: int = 0,
             horizon: str = "1", extra_steps_per_subgoal: int = 0, **kw) -> "LookupPrefetcher":
        return cls(json.loads(Path(path).read_text()), latency_steps, q, margin, horizon, extra_steps_per_subgoal, **kw)

    def horizon(self, task: str, k: int, elapsed: int, t: int | None = None) -> int:
        if not self.fire(task, k, elapsed):
            return 0
        if self.now_table is not None and self.deadline is not None and t is not None:
            return min(self._horizon(task, k, elapsed), self.deadline_cap(task, k, elapsed, t))
        return min(self._horizon(task, k, elapsed), self.acc_cap(task, k))

    def acc(self, task: str, k: int, j: int) -> float:
        acc = self.acc_table.get(task, {})
        if any(key.startswith("k") for key in acc):
            return acc.get(f"k{min(int(k), 2)}:{j}", 0.0)
        return acc.get(str(j), 0.0)

    def acc_now(self, task: str, k: int) -> float:
        tab = self.now_table.get(task) or self.now_table.get("*") or {}
        v = tab.get(f"k{min(int(k), 2)}")
        if v is None:
            v = sum(tab.values()) / len(tab) if tab else 1.0
        return v

    def p_on_time(self, task: str, k: int, elapsed: int, t: int) -> float:
        """反应式（剩下的子任务都等 L 再执行）在时限内完成的概率：剩余执行时间按时长表分位数取正态近似。"""
        qs = self.table.get(task, {})
        n_rem = max(int(self.n_table.get(task, len(qs))) - int(k) - 1, 0)
        cur = qs.get(str(k), [0, 0, 0])
        mu, var = max(cur[1] - elapsed, 0.0), ((cur[2] - cur[0]) / 2.563) ** 2
        for kk in range(int(k) + 1, int(k) + 1 + n_rem):
            q = qs.get(str(kk))
            if q is not None:
                mu += q[1]
                var += ((q[2] - q[0]) / 2.563) ** 2
        slack = self.deadline - t - mu - n_rem * self.L
        return 0.5 * (1.0 + math.erf(slack / (math.sqrt(var) + 1.0) / math.sqrt(2.0)))

    def deadline_cap(self, task: str, k: int, elapsed: int, t: int) -> int:
        """截止时间感知的相对可知性视野。
        时限够用（反应式按时完成的概率 ≥ p_switch）：准确率优先——只提前规划"现在向前看的准确率不低于到时再问"的深度，
          a(k, j) ≥ a_now(k + j)；提前规划只省时间，不能拿准确率去换。
        时限不够（反应式多半会超时）：时间优先——向前规划到"说对比说错更可能"的深度，a(k, j) ≥ min(tau_low, a_now)（tau_low = 0.5）。
        p_switch、tau_low 取自然的 0.5，不调参；准确率表、时长表、子任务个数都来自训练 / 验证集。"""
        p0 = self.p_on_time(task, k, elapsed, t)
        acc_first = p0 >= self.p_switch
        j = 0
        while True:
            a = self.acc(task, k, j + 1)
            now = self.acc_now(task, k + j + 1)
            bar = now if acc_first else min(self.tau_low, now)   # 时间优先也不比"到时再问"要求更高
            if a <= 0 or a < bar:
                break
            j += 1
            if j >= 64:
                break
        if not self.decisions or self.decisions[-1]["k"] != k or self.decisions[-1]["J"] != j:
            self.decisions.append({"t": int(t), "k": int(k), "p_on_time": round(p0, 3), "mode": "accuracy" if acc_first else "time", "J": j})
        return j

    def acc_cap(self, task: str, k: int = 0) -> int:
        """可知性感知的视野：只向前规划验证集上"此刻请求、第 j 个"准确率 ≥ τ 的深度。
        表里有按请求时所处子任务分桶的键 "k{0|1|2}:{j}"（k ≥ 2 归一桶）时按请求时刻查——规划器在第一个子任务里照任务目标一次写全
        往往很准，执行到中途再向前看就常出错（要从画面里数进度），而信息后揭示的任务正好相反；否则退回只按深度的键 "{j}"。"""
        if self.acc_tau <= 0:
            return 10 ** 6
        acc = self.acc_table.get(task, {})
        kb = min(int(k), 2)
        keyed = any(key.startswith("k") for key in acc)
        key = (lambda j: f"k{kb}:{j}") if keyed else (lambda j: str(j))
        j = 0
        while acc.get(key(j + 1), 0.0) >= self.acc_tau:
            j += 1
        return j

    def _horizon(self, task: str, k: int, elapsed: int) -> int:
        if self.horizon_mode != "adaptive":
            return int(self.horizon_mode)
        # 自适应：这次计划约在 L 步后送达；送达后再发请求，下一次最早还要 L 步。
        # 所以这次要覆盖"下一次送达（约 2L + 解码开销）之前"预计会开始的全部子任务；用中位数时长估计开始时刻，至少 1 个。
        qs = self.table.get(task, {})
        start = qs.get(str(k), [0, 0, 0])[1] - elapsed      # 子任务 k+1 预计开始的时刻（相对现在）
        m = 1
        while True:
            dur = qs.get(str(k + m))
            nxt_start = start + (dur[1] if dur is not None else float("inf"))   # 子任务 k+m+1 预计开始的时刻
            if qs.get(str(k + m + 1)) is None or nxt_start >= 2 * self.L + m * self.extra_steps_per_subgoal:
                break
            # 计划约在 L + m*extra 步后送达；子任务 k+m+1 要等到 nxt_start 才开始，在缓存里等得太久就不再提前规划它
            if self.max_wait is not None and nxt_start - (self.L + (m + 1) * self.extra_steps_per_subgoal) > self.max_wait:
                break
            start = nxt_start
            m += 1
        return m

    def fire(self, task: str, k: int, elapsed: int) -> bool:
        qs = self.table.get(task, {}).get(str(k))
        if qs is None:
            return False
        return qs[self.q] - elapsed <= self.L + self.margin


class FixedLeadPrefetcher:
    """测试和消融用：子任务开始后固定第 lead 步触发。"""

    def __init__(self, lead: int):
        self.lead = lead

    def fire(self, task: str, k: int, elapsed: int) -> bool:
        return elapsed >= self.lead
