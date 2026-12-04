"""E2.1 剩余步数预测器：从轨迹构造逐步样本，训练分位数回归，并在验证集上离线模拟预测性预取。

用法（服务器，分析环境）：
    python -m s15.predictor --data $S15_ROOT/runs/E2collect --out $S15_ROOT/runs/E2predictor

样本：每个"有标签"的步 t（处于某个子任务、且知道它何时结束）。
特征只用部署时能拿到的信息：任务、当前子任务序号、在当前子任务里已走的步数、关节状态、最近的运动幅度。
（"当前子任务从哪一步开始"在部署时对应"当前计划生效的时刻"；这里用环境真值近似。）
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from .trace import remaining_steps

TASKS = ["StopCube", "PickXtimes", "SwingXtimes", "BinFill", "ButtonUnmaskSwap", "VideoUnmaskSwap", "PatternLock", "RouteStick"]
QUANTILES = (0.1, 0.5, 0.9)


def episode_samples(npz_path: Path, success_step: int | None, stride: int = 2):
    d = np.load(npz_path, allow_pickle=False)
    states = d["states"]
    n = len(states)
    if n < 2:
        return None
    sw = d["switches"]
    idx, rem = remaining_steps(n, sw, success_step)
    starts = np.zeros(n, np.int32)
    for i, (t0, _) in enumerate(sw):
        t1 = sw[i + 1][0] if i + 1 < len(sw) else n
        starts[max(0, t0):min(n, t1)] = t0
    task = npz_path.name.split("_ep")[0]
    tid = TASKS.index(task)
    dq = np.vstack([np.zeros((1, 8), np.float32), np.diff(states, axis=0)])
    speed = np.linalg.norm(dq[:, :7], axis=1)
    cs = np.concatenate([[0.0], np.cumsum(speed)])
    rows, ys, groups = [], [], []
    for t in range(0, n, stride):
        if rem[t] <= 0:
            continue
        elapsed = t - starts[t]
        w4 = (cs[t + 1] - cs[max(0, t - 3)])
        w16 = (cs[t + 1] - cs[max(0, t - 15)])
        onehot = np.zeros(len(TASKS), np.float32)
        onehot[tid] = 1
        rows.append(np.concatenate([onehot, [idx[t], elapsed, w4, w16, speed[t]], states[t]]))
        ys.append(rem[t])
        groups.append((tid, int(idx[t]), int(elapsed)))
    if not rows:
        return None
    return np.asarray(rows, np.float32), np.asarray(ys, np.float32), groups, (tid, sw, n, success_step)


def load_split(root: Path, split: str, stride: int = 2):
    X, Y, G, E, EP = [], [], [], [], []
    for res in sorted((root / split).glob("*/episodes.jsonl")):
        meta = {(r["task"], r["episode"]): r for r in map(json.loads, res.read_text().splitlines()) if r.get("flag") != "error"}
        for npz in sorted((res.parent / "traces").glob("*.npz")):
            task, ep = npz.stem.split("_ep")
            r = meta.get((task, int(ep)))
            if r is None:
                continue
            out = episode_samples(npz, r.get("success_step") if r["flag"] == "success" else None, stride)
            if out is None:
                continue
            x, y, g, info = out
            X.append(x); Y.append(y); G += g; E += [len(EP)] * len(y); EP.append((task, int(ep), info))
    return np.concatenate(X), np.concatenate(Y), G, np.asarray(E), EP


class LookupBaseline:
    """每个 (任务, 子任务序号) 的历史时长分位数，减去已走步数。"""

    def fit(self, groups, y):
        dur = {}
        for (tid, k, el), r in zip(groups, y):
            dur.setdefault((tid, k), []).append(el + r)
        self.q = {key: np.quantile(v, QUANTILES) for key, v in dur.items()}
        allv = np.concatenate([np.asarray(v) for v in dur.values()])
        self.default = np.quantile(allv, QUANTILES)
        return self

    def predict(self, groups):
        return np.array([np.maximum(self.q.get((tid, k), self.default) - el, 1) for tid, k, el in groups])


def fit_gbm(X, y):
    from sklearn.ensemble import HistGradientBoostingRegressor
    models = []
    for q in QUANTILES:
        m = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=300, learning_rate=0.08,
                                          max_leaf_nodes=63, min_samples_leaf=40, random_state=0)
        m.fit(X, y)
        models.append(m)
    return models


def predict_gbm(models, X):
    return np.stack([m.predict(X) for m in models], axis=1)


def metrics(pred, y):
    lo, med, hi = pred[:, 0], pred[:, 1], pred[:, 2]
    return {"mae_median": float(np.mean(np.abs(med - y))),
            "mae_median_rel": float(np.median(np.abs(med - y) / np.maximum(y, 1))),
            "coverage_10_90": float(np.mean((y >= lo) & (y <= hi))),
            "below_q10": float(np.mean(y < lo))}


def offline_prefetch(pred, y, groups, eps, latencies=(20, 60, 120), qcol=0):
    """离线模拟：每个子任务里，第一次出现 预测分位数 ≤ L 的那一步发请求，t+L 送达。

    与反应式（子任务结束才请求，等满 L）比较：
      wait  = max(0, 送达 - 子任务结束)：仍需停下等的步数（反应式恒为 L）
      early = max(0, 子任务结束 - 送达)：计划提前到达多少步（越大越可能过时）
    只看每个子任务内的采样步（stride 采样，误差在 stride 以内）。"""
    seg = {}
    for i, (tid, k, el) in enumerate(groups):
        seg.setdefault((int(eps[i]), tid, k), []).append(i)
    out = {}
    for L in latencies:
        waits, earlies, n = [], [], 0
        for key, ids in seg.items():
            ids = sorted(ids, key=lambda j: groups[j][2])
            end = groups[ids[0]][2] + y[ids[0]]  # 子任务时长（相对子任务起点）
            fire = next((groups[j][2] for j in ids if pred[j, qcol] <= L), None)
            if fire is None:
                fire = end  # 预测一直没触发：退化为反应式
            deliver = fire + L
            waits.append(max(0.0, deliver - end)); earlies.append(max(0.0, end - deliver)); n += 1
        out[L] = {"segments": n, "mean_wait": float(np.mean(waits)), "reactive_wait": float(L),
                  "saved_frac": float(1 - np.mean(waits) / L) if L else 0.0,
                  "median_early": float(np.median(earlies)), "frac_early_gt_L": float(np.mean(np.array(earlies) > L))}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--stride", type=int, default=2)
    a = p.parse_args()
    root, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    Xtr, ytr, gtr, _, eptr = load_split(root, "train", a.stride)
    Xva, yva, gva, eva, epva = load_split(root, "val", a.stride)
    print(f"train samples {len(ytr)} from {len(eptr)} episodes; val samples {len(yva)} from {len(epva)} episodes", flush=True)

    base = LookupBaseline().fit(gtr, ytr)
    # 导出查表：{task: {k: [q10, q50, q90]}}，仿真里的 LookupPrefetcher 直接读这个文件（训练集统计，不含验证集/测试集）
    table = {}
    for (tid, k), qs in base.q.items():
        table.setdefault(TASKS[tid], {})[str(k)] = [float(x) for x in qs]
    (out / "lookup_table.json").write_text(json.dumps(table, indent=1))
    pb = base.predict(gva)
    gbm = fit_gbm(Xtr, ytr)
    pg = predict_gbm(gbm, Xva)

    report = {"n_train": int(len(ytr)), "n_val": int(len(yva)),
              "lookup": metrics(pb, yva), "gbm": metrics(pg, yva),
              "prefetch_lookup_q10": offline_prefetch(pb, yva, gva, eva, qcol=0),
              "prefetch_gbm_q10": offline_prefetch(pg, yva, gva, eva, qcol=0),
              "prefetch_gbm_q50": offline_prefetch(pg, yva, gva, eva, qcol=1)}
    per_task = {}
    for tid, task in enumerate(TASKS):
        m = np.array([g[0] == tid for g in gva])
        if m.any():
            per_task[task] = {"lookup_mae": float(np.mean(np.abs(pb[m, 1] - yva[m]))),
                              "gbm_mae": float(np.mean(np.abs(pg[m, 1] - yva[m]))),
                              "median_remaining": float(np.median(yva[m]))}
    report["per_task"] = per_task
    (out / "report.json").write_text(json.dumps(report, indent=2))
    with open(out / "gbm.pkl", "wb") as f:
        pickle.dump({"models": gbm, "tasks": TASKS, "quantiles": QUANTILES, "stride": a.stride}, f)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
