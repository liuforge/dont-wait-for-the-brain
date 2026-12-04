"""子任务完成检测器（docs/完成检测器设计.md）：去掉"子任务何时完成用环境真值"这一调度 oracle。

第一阶段：只用部署时拿得到的低维信号——任务、当前子任务模板、已走步数、关节与夹爪状态及其近期变化、上一步动作——
训练梯度提升二分类器判断"当前子任务是否已完成"。在线规则：每 4 步判断一次，概率 ≥ θ 连续 c 次才判定完成。

离线评测（验证集轨迹）：每个子任务切换的检测延迟（判定时刻 − 真值切换时刻）、提前误报率（真值切换前就判完成）、漏检率。
对照：时长中位数（"已走步数 ≥ 训练集该子任务时长中位数"就判完成，不看状态）。

用法（服务器，仿真环境的 python，含 sklearn）：
    python -m s15.detector --data $S15_ROOT/runs/E2collect --out $S15_ROOT/runs/detector
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from . import S15_ROOT

TASKS = ["StopCube", "PickXtimes", "SwingXtimes", "BinFill", "ButtonUnmaskSwap", "VideoUnmaskSwap", "PatternLock", "RouteStick"]
CHECK_EVERY = 4      # 每 4 步判断一次（与 VLA 动作块 16 步相比足够密）
POS_WINDOW = 8       # 正例只取真值切换后的 8 步：部署时检测到之前机器人在等或继续旧子目标，切换后太久的画面分布不同


def _norm(s: str) -> str:
    import re
    s = re.sub(r"<[^>]*>", " ", s.lower())
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", s).split())


class Featurizer:
    """把 (轨迹, 时刻 t, 当前子任务起点 s, 当前子任务模板) 变成特征向量。模板编号来自训练集出现过的子任务名。"""

    def __init__(self, templates: list[str] | None = None):
        self.templates = templates or []
        self.tid = {t: i for i, t in enumerate(self.templates)}

    def fit_templates(self, names):
        self.templates = sorted({_norm(n) for n in names if n})
        self.tid = {t: i for i, t in enumerate(self.templates)}
        return self

    def template_id(self, name: str) -> int:
        return self.tid.get(_norm(name), -1)

    def __call__(self, task: str, states: np.ndarray, actions: np.ndarray, t: int, start: int, name: str) -> np.ndarray:
        onehot = np.zeros(len(TASKS), np.float32)
        if task in TASKS:   # 未知任务（单元测试）给全零
            onehot[TASKS.index(task)] = 1
        s = states[t]
        out = [onehot, np.array([self.template_id(name), t - start], np.float32), s.astype(np.float32)]
        for w in (4, 16, 32):
            out.append((s - states[max(start, t - w)]).astype(np.float32))          # 子任务内的近期变化
        grip = states[start:t + 1, 7]
        out.append(np.array([grip.max() - grip[-1], grip[-1] - grip.min(),       # 夹爪自子任务开始以来的开合幅度
                             float(np.abs(np.diff(grip)).sum()) if len(grip) > 1 else 0.0], np.float32))
        a_prev = actions[t - 1] if t > 0 else np.zeros_like(actions[0])
        g_cmd = actions[max(start, 0):t, 7] if t > start else actions[t:t + 1, 7] * 0
        out.append(np.array([a_prev[7], float((np.abs(np.diff(g_cmd)) > 0.5).sum()) if len(g_cmd) > 1 else 0.0], np.float32))
        sp = np.linalg.norm(np.diff(states[max(start, t - 16):t + 1, :7], axis=0), axis=1) if t > start else np.zeros(1)
        out.append(np.array([sp[-4:].mean() if len(sp) else 0.0, sp.mean() if len(sp) else 0.0], np.float32))
        return np.concatenate(out)


def _requests(d) -> list[int] | None:
    """延迟切换轨迹的 meta 里存了每次请求（= 实际换子目标）的时刻；旧轨迹没有。"""
    import ast
    try:
        meta = ast.literal_eval(str(d["meta"]))
    except Exception:
        return None
    return meta.get("requests") if isinstance(meta, dict) else None


def iter_episodes(root: Path, split: str):
    for res in sorted((root / split).glob("*/episodes.jsonl")):
        meta = {(r["task"], r["episode"]): r for r in map(json.loads, res.read_text().splitlines()) if r.get("flag") != "error"}
        for npz in sorted((res.parent / "traces").glob("*.npz")):
            task, ep = npz.stem.split("_ep")
            if (task, int(ep)) not in meta:
                continue
            d = np.load(npz, allow_pickle=False)
            sw = [(int(t), int(k)) for t, k in d["switches"]]
            names = [str(x) for x in d["switch_names"]]
            if len(sw) < 2:
                continue
            yield task, int(ep), d["states"], d["actions"], sw, names, _requests(d)


def segments(sw, requests=None):
    """可检测的切换：(i, 起点, 真值结束 e, 窗口终点)。最后一个子任务由环境的成功信号结束，不需要检测。
    - 旧轨迹（真值切换时立刻换子目标）：起点 = 真值切换，窗口终点 = e + POS_WINDOW（有泄漏，只作对照）
    - 延迟切换轨迹：起点 = 子任务 i 的计划实际生效（请求）时刻 a_i；真值在 e 完成；直到 a_{i+1} 机器人仍按旧子目标执行，
      窗口终点 = a_{i+1}（之后是新子目标的动作，不能再用）"""
    out = []
    for i in range(len(sw) - 1):
        e = sw[i + 1][0]
        if requests is None:
            out.append((i, sw[i][0], e, e + POS_WINDOW))
            continue
        a_i = next((r for r in requests if r >= sw[i][0]), None)
        a_n = next((r for r in requests if r >= e), None)
        if a_i is None or a_n is None or a_i >= e:
            continue
        out.append((i, a_i, e, a_n))
    return out


def build(root: Path, split: str, fz: Featurizer, stride: int = 2):
    X, Y, meta = [], [], []
    for task, ep, states, actions, sw, names, req in iter_episodes(root, split):
        n = len(states)
        for i, s, e, w in segments(sw, req):
            for t in range(s + 1, min(n, w), stride):
                X.append(fz(task, states, actions, t, s, names[i]))
                Y.append(1 if t >= e else 0)
                meta.append((task, i))
    return np.asarray(X, np.float32), np.asarray(Y, np.int8), meta


def simulate(model, fz, root: Path, split: str, theta: float, consec: int, max_after: int = 200):
    """在线模拟：子任务 i 从起点开始每 CHECK_EVERY 步判断；p ≥ θ 连续 consec 次即判定完成。
    延迟 = 判定时刻 − 真值结束（负数 = 提前误报）。到真值结束后 max_after 步还没判定记为漏检。"""
    rows = []
    for task, ep, states, actions, sw, names, req in iter_episodes(root, split):
        n = len(states)
        for i, s, e, w in segments(sw, req):
            hits, fired = 0, None
            end = min(n, w) if req is not None else min(n, e + max_after)   # 延迟切换数据只能看到窗口终点
            for t in range(s + CHECK_EVERY, end, CHECK_EVERY):
                p = model.predict_proba(fz(task, states, actions, t, s, names[i])[None])[0, 1]
                hits = hits + 1 if p >= theta else 0
                if hits >= consec:
                    fired = t
                    break
            rows.append({"task": task, "ep": ep, "k": i, "start": s, "end": e, "window": end, "fire": fired,
                         "delay": None if fired is None else fired - e, "window_after_end": end - e})
    return rows


def summarize(rows):
    """延迟切换数据里"窗口内没判定"不等于漏检（只是窗口太短），单列为 not_in_window。"""
    d = [r["delay"] for r in rows if r["delay"] is not None]
    early = [x for x in d if x < 0]
    late = [x for x in d if x >= 0]
    return {"n": len(rows), "early_rate": len(early) / len(rows), "miss_rate": sum(r["delay"] is None for r in rows) / len(rows),
            "within_8": sum(0 <= x <= 8 for x in d) / len(rows), "within_16": sum(0 <= x <= 16 for x in d) / len(rows),
            "median_delay": float(np.median(late)) if late else None, "p90_delay": float(np.percentile(late, 90)) if late else None}


def duration_baseline(root: Path, train: str, split: str, q: float = 0.5):
    """不看状态：已走步数 ≥ 训练集该（任务, 模板）时长的 q 分位数就判完成。"""
    durs = {}
    for task, ep, states, actions, sw, names, req in iter_episodes(root, train):
        for i, s, e, w in segments(sw, req):
            durs.setdefault((task, _norm(names[i])), []).append(e - s)
    rows = []
    for task, ep, states, actions, sw, names, req in iter_episodes(root, split):
        for i, s, e, w in segments(sw, req):
            v = durs.get((task, _norm(names[i])))
            fire = s + int(np.quantile(v, q)) if v else None
            rows.append({"task": task, "ep": ep, "k": i, "delay": None if fire is None else fire - e})
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=f"{S15_ROOT}/runs/E2collect")
    p.add_argument("--out", default=f"{S15_ROOT}/runs/detector")
    p.add_argument("--thetas", default="0.5,0.6,0.7,0.8,0.9,0.95")
    p.add_argument("--consec", default="1,2,3")
    a = p.parse_args()
    root, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    names = [n for *_, names, _ in iter_episodes(root, "train") for n in names]
    fz = Featurizer().fit_templates(names)
    X, Y, _ = build(root, "train", fz)
    print(f"[det] train samples {len(Y)}  positives {Y.mean():.3f}  features {X.shape[1]}  templates {len(fz.templates)}", flush=True)
    from sklearn.ensemble import HistGradientBoostingClassifier
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=40,
                                           class_weight="balanced", random_state=0).fit(X, Y)
    Xv, Yv, _ = build(root, "val", fz)
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(Yv, model.predict_proba(Xv)[:, 1])
    print(f"[det] val samples {len(Yv)}  AUC {auc:.3f}", flush=True)

    report = {"auc_val": auc, "grid": {}, "baseline": {}}
    for q in (0.3, 0.5, 0.7):
        report["baseline"][f"duration_q{q}"] = summarize(duration_baseline(root, "train", "val", q))
    for th in [float(x) for x in a.thetas.split(",")]:
        for c in [int(x) for x in a.consec.split(",")]:
            rows = simulate(model, fz, root, "val", th, c)
            report["grid"][f"theta={th},c={c}"] = summarize(rows) | {"by_task": {
                t: summarize([r for r in rows if r["task"] == t]) for t in sorted({r["task"] for r in rows})}}
            g = report["grid"][f"theta={th},c={c}"]
            print(f"[det] θ={th} c={c}: early {g['early_rate']:.3f} miss {g['miss_rate']:.3f} "
                  f"median delay {g['median_delay']} p90 {g['p90_delay']}", flush=True)
    for k, v in report["baseline"].items():
        print(f"[det] baseline {k}: early {v['early_rate']:.3f} miss {v['miss_rate']:.3f} median delay {v['median_delay']} p90 {v['p90_delay']}")
    (out / "report.json").write_text(json.dumps(report, indent=1))
    pickle.dump({"model": model, "templates": fz.templates}, open(out / "detector.pkl", "wb"))
    export_numpy(out / "detector.pkl", Xv)


def export_numpy(pkl: Path, X_check: np.ndarray, n_check: int = 2000) -> None:
    """导出纯 numpy 版本并自检：与 sklearn 的概率逐样本一致（误差 < 1e-6）才写出 detector_np.pkl。"""
    d = pickle.load(open(pkl, "rb"))
    npm = NumpyHGB(NumpyHGB.export(d["model"]))
    idx = np.random.default_rng(0).choice(len(X_check), min(n_check, len(X_check)), replace=False)
    a, b = d["model"].predict_proba(X_check[idx])[:, 1], npm.predict_proba(X_check[idx])[:, 1]
    err = float(np.max(np.abs(a - b)))
    print(f"[det] numpy export max |p_sklearn - p_numpy| = {err:.2e} on {len(idx)} samples", flush=True)
    assert err < 1e-6, err
    pickle.dump({"numpy": NumpyHGB.export(d["model"]), "templates": d["templates"]}, open(pkl.with_name("detector_np.pkl"), "wb"))


if __name__ == "__main__":
    main()


class NumpyHGB:
    """sklearn HistGradientBoostingClassifier（二分类）的纯 numpy 推理：仿真环境里没有 sklearn，也不改那个环境。
    导出各棵树的节点数组；概率 = sigmoid(基线 + Σ 叶子值)。与 sklearn 的一致性由 export_numpy 时的自检保证。"""

    def __init__(self, d: dict):
        self.base = float(d["base"])
        self.trees = d["trees"]   # 每棵树：feature, threshold, left, right, is_leaf, value, missing_left

    @staticmethod
    def export(model) -> dict:
        trees = []
        for (pred,) in model._predictors:
            n = pred.nodes
            trees.append({k: np.asarray(n[f]) for k, f in (("feature", "feature_idx"), ("threshold", "num_threshold"),
                          ("left", "left"), ("right", "right"), ("is_leaf", "is_leaf"), ("value", "value"),
                          ("missing_left", "missing_go_to_left"))})
        return {"base": float(np.ravel(model._baseline_prediction)[0]), "trees": trees}

    def raw(self, x: np.ndarray) -> float:
        tot = self.base
        for tr in self.trees:
            i = 0
            while not tr["is_leaf"][i]:
                v = x[tr["feature"][i]]
                go_left = tr["missing_left"][i] if np.isnan(v) else v <= tr["threshold"][i]
                i = tr["left"][i] if go_left else tr["right"][i]
            tot += tr["value"][i]
        return tot

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = np.array([1 / (1 + np.exp(-self.raw(x))) for x in np.atleast_2d(X)])
        return np.stack([1 - p, p], axis=1)


class OnlineDetector:
    """闭环用：逐步接收观测与动作，每 CHECK_EVERY 步判断一次当前子任务是否完成（概率 ≥ θ 连续 consec 次）。

    下标约定与训练一致：轨迹第 i 条记录 = 第 i+1 步之后的观测；循环第 t 步时最新可用的是第 t-1 条，特征取 i = t-1。
    """

    def __init__(self, model, templates: list[str], theta: float = 0.8, consec: int = 2,
                 suspect_hold: bool = False, watchdog: dict | None = None, watchdog_factor: float = 1.5, watchdog_margin: int = 50):
        self.model, self.fz = model, Featurizer(templates)
        self.theta, self.consec = theta, consec
        # 起疑即停：最近一次判断已过阈值但还没连续 consec 次时，让机器人先停下等下一次判断（减少完成后继续执行旧子目标）
        self.suspect_hold = suspect_hold
        # 看门狗：当前子任务已执行超过 watchdog[task][k] 的 q90 时长 × factor + margin 仍未判定，就强制判定完成（防止漏检卡死）
        self.watchdog, self.wd_factor, self.wd_margin = watchdog or {}, watchdog_factor, watchdog_margin
        self.forced = 0
        self.states: list = []
        self.actions: list = []
        self.hits = 0
        self.last_check = None

    @classmethod
    def load(cls, path: str, theta: float, consec: int, **kw) -> "OnlineDetector":
        """detector_np.pkl：纯 numpy 模型（仿真环境用）；detector.pkl：sklearn 模型（分析环境用）。"""
        d = pickle.load(open(path, "rb"))
        model = NumpyHGB(d["numpy"]) if "numpy" in d else d["model"]
        return cls(model, d["templates"], theta, consec, **kw)

    @property
    def suspect(self) -> bool:
        return self.suspect_hold and 0 < self.hits < self.consec

    def watchdog_due(self, task: str, k: int, elapsed: int) -> bool:
        q = self.watchdog.get(task, {}).get(str(k))
        return q is not None and elapsed > q[2] * self.wd_factor + self.wd_margin

    def observe(self, state, action) -> None:
        self.states.append(np.asarray(state, np.float32))
        self.actions.append(np.asarray(action, np.float32))

    def reset(self) -> None:
        self.hits, self.last_check = 0, None

    def check(self, task: str, t: int, start: int, name: str, k: int | None = None, **kw) -> bool:
        if k is not None and self.watchdog_due(task, k, t - start):
            self.forced += 1
            return True
        p = self.score(task, t, start, name)
        if p is None:
            return False
        self.hits = self.hits + 1 if p >= self.theta else 0
        return self.hits >= self.consec

    def score(self, task: str, t: int, start: int, name: str) -> float | None:
        """按判断节奏（每 CHECK_EVERY 步）返回"当前子任务已完成"的概率；不到判断时刻返回 None。"""
        i, s = t - 1, max(0, start - 1)
        if i <= s or (self.last_check is not None and t - self.last_check < CHECK_EVERY):
            return None
        self.last_check = t
        x = self.fz(task, np.asarray(self.states), np.asarray(self.actions), i, s, name)
        return float(self.model.predict_proba(x[None])[0, 1])
