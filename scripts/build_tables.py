"""E24：给新任务建表（只用 train / val，不碰 test）。
  durations：零延迟 train 回合的子任务切换时刻 → 各 (任务, 子任务序号) 时长的 q10/q50/q90（步），并入原查表；
  acctable ：验证集闭环里真实规划器的日志 → 按"请求时所处子任务 k（0/1/≥2）× 向前第 j 个"的规划准确率（可知性感知视野用）。
用法：
  python build_tables.py durations --base lookup_table.json --runs <E24/L0_train_s42> --out lookup_table_ext.json
  python build_tables.py vocab --base vocab_train.json --runs <E24/L0_train_s42> --out vocab_ext.json
  python build_tables.py acctable --runs <val 运行目录...> --out acc_k.json [--min-n 10]
截止时间感知视野：
  python build_tables.py nowtable --runs <val 运行目录...> --out now.json   # 在第 k 个子任务当场请求的准确率（k ≥ 2 归一桶）
  python build_tables.py ntable --runs <零延迟 train 运行目录> --out n.json   # 各任务末个子任务序号 + 1 的中位数
E26（标定量与迁移）：--episodes 0-4 只用这些回合；--lto 留一任务：每个任务的表只用**其他**任务的数据
  （时长表：其他任务全部子任务时长合并成一组分位数，每个子任务序号都用它；准确率表：其他任务按 (k, j) 合并）。
"""
import argparse
import collections
import json
from pathlib import Path
from statistics import mean

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["durations", "acctable", "vocab", "nowtable", "ntable"])
p.add_argument("--runs", nargs="+", required=True)
p.add_argument("--base", default=None)
p.add_argument("--out", required=True)
p.add_argument("--min-n", type=int, default=10)
p.add_argument("--episodes", default=None, help="只用这些回合，如 0-4")
p.add_argument("--lto", action="store_true", help="留一任务（E26）")
p.add_argument("--min-dur", type=int, default=5, help="时长表：每个 (任务, 子任务) 至少几个样本")
p.add_argument("--fill", action="store_true", help="时长表：样本不够的子任务序号（0–40）用本任务全部子任务合并的分位数（少量标定回合时）")
p.add_argument("--pool-tasks", default=None, help="留一任务时只从这些任务（逗号分隔）取数据")
a = p.parse_args()
EPS = None
if a.episodes:
    lo, hi = (int(x) for x in a.episodes.split("-"))
    EPS = set(range(lo, hi + 1))


def records(dirs):
    for d in dirs:
        for f in Path(d).glob("*/episodes.jsonl"):
            for l in f.read_text().splitlines():
                if l.strip():
                    r = json.loads(l)
                    if r.get("flag") != "error" and (EPS is None or r.get("episode") in EPS):
                        yield r


if a.mode == "durations":
    table = json.loads(Path(a.base).read_text()) if a.base else {}
    durs = collections.defaultdict(list)
    for r in records(a.runs):
        sw = r["switches"]                       # [[起始步, 子任务序号, 子任务名], ...]
        end = r["success_step"] if r.get("flag") == "success" else None
        for i, (t0, k, *_) in enumerate(sw):
            t1 = sw[i + 1][0] if i + 1 < len(sw) else end
            if t1 is not None and t1 > t0:
                durs[(r["task"], int(k))].append(t1 - t0)
    if a.lto:
        tasks = a.pool_tasks.split(",") if a.pool_tasks else sorted({t for t, _ in durs})
        for task in tasks:
            pool = [x for (t, _), v in durs.items() if t != task and t in tasks for x in v]
            q = [float(x) for x in np.quantile(pool, (0.1, 0.5, 0.9))]
            table[task] = {str(k): q for k in range(41)}
    else:
        for (task, k), v in sorted(durs.items()):
            if len(v) >= a.min_dur:
                table.setdefault(task, {})[str(k)] = [float(x) for x in np.quantile(v, (0.1, 0.5, 0.9))]
        if a.fill:
            for task in sorted({t for t, _ in durs}):
                pool = [x for (t, _), v in durs.items() if t == task for x in v]
                q = [float(x) for x in np.quantile(pool, (0.1, 0.5, 0.9))]
                for k in range(41):
                    table.setdefault(task, {}).setdefault(str(k), q)
    Path(a.out).write_text(json.dumps(table, indent=1))
    print({t: {k: [round(x) for x in q] for k, q in d.items()} for t, d in table.items() if t in {r for r, _ in durs}})
elif a.mode == "nowtable":
    acc = collections.defaultdict(list)
    for r in records(a.runs):
        for e in r.get("planner", []):
            if e.get("kind") == "now" and "correct" in e:
                acc[(r["task"], min(e["task_index"], 2))].append(e["correct"])
    out = collections.defaultdict(dict)
    for (task, kb), v in sorted(acc.items()):
        if len(v) >= a.min_n:
            out[task][f"k{kb}"] = round(mean(v), 3)
    Path(a.out).write_text(json.dumps(out, indent=1))
    for t, d in out.items():
        print(t, d)
elif a.mode == "ntable":
    ns = collections.defaultdict(list)
    for r in records(a.runs):
        if r.get("flag") == "success":
            ns[r["task"]].append(max(s[1] for s in r["switches"]) + 1)   # 末个子任务序号 + 1（有的任务从序号 2 开始）
    out = {t: float(np.median(v)) for t, v in sorted(ns.items())}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(out)
elif a.mode == "vocab":
    voc = json.loads(Path(a.base).read_text()) if a.base else {}
    new = collections.defaultdict(set)
    for r in records(a.runs):
        new[r["task"]].update(s[2] for s in r["switches"] if len(s) > 2 and s[2])
    for t, v in new.items():
        voc[t] = sorted(v)
    Path(a.out).write_text(json.dumps(voc, indent=1))
    print({t: sorted(v) for t, v in new.items()})
else:
    acc = collections.defaultdict(list)
    for r in records(a.runs):
        for e in r.get("planner", []):
            if e.get("kind") == "ahead" and "correct" in e:
                k = e["task_index"] - e["depth"]
                acc[(r["task"], min(k, 2), e["depth"])].append(e["correct"])
    out = collections.defaultdict(dict)
    if a.lto:
        tasks = sorted({t for t, _, _ in acc})
        for task in tasks:
            pool = collections.defaultdict(list)
            for (t, kb, j), v in acc.items():
                if t != task:
                    pool[(kb, j)] += v
            for (kb, j), v in sorted(pool.items()):
                if len(v) >= a.min_n:
                    out[task][f"k{kb}:{j}"] = round(mean(v), 3)
    else:
        for (task, kb, j), v in sorted(acc.items()):
            if len(v) >= a.min_n:
                out[task][f"k{kb}:{j}"] = round(mean(v), 3)
    Path(a.out).write_text(json.dumps(out, indent=1))
    for t, d in out.items():
        print(t, d)
