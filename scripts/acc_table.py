"""方案 B 的校准表：从验证集闭环运行的规划器日志里，统计各任务向前第 j 个子目标的规划正确率。

用法：python acc_table.py <运行目录，如 runs/E6/P6_regr_cal_s42> <输出 json> [--min-n 20]
输出：{task: {"1": acc, "2": acc, ...}}；样本数 < min-n 的深度记为 0（保守：不向前规划到那里）。
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])
min_n = int(sys.argv[sys.argv.index("--min-n") + 1]) if "--min-n" in sys.argv else 20
c = defaultdict(lambda: [0, 0])
for f in root.glob("*/episodes.jsonl"):
    for line in f.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        for e in r.get("planner", []):
            if e.get("kind") == "ahead" and "depth" in e:
                c[(r["task"], e["depth"])][0] += bool(e["correct"])
                c[(r["task"], e["depth"])][1] += 1
table = defaultdict(dict)
for (task, j), (k, n) in sorted(c.items()):
    table[task][str(j)] = round(k / n, 4) if n >= min_n else 0.0
    print(f"{task:18s} depth {j}: {k}/{n} = {k / n:.3f}" + ("" if n >= min_n else "  (too few -> 0)"))
out.write_text(json.dumps(table, indent=1))
