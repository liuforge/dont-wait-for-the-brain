"""共享队列式作业：同一节点上的所有 worker 拿到同一批作业行（起点错开），按回合认领互相让开（见 run.py 的 .claims）。

用法：python make_shared_jobs.py configs/e2c_pilot.json
配置里 placement 指定每台机器跑哪些任务（成对比较的两边因此在同型号卡上）、用哪些卡、每卡几个 worker。
输出：jobs/<实验名>/<host>_gpu<g>_w<k>.txt；每个 worker 写 <配置>/<任务>@<host>w<n>/episodes.jsonl。
"""
import json
import os

os.environ.setdefault("S15_ROOT", "/mnt/proj/s15")   # 配置里的路径写成 ${S15_ROOT}/...
import sys
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text())
root = os.path.expandvars(cfg.get("root", f"${{S15_ROOT}}/runs/{cfg['name']}"))   # 可选：写进已有实验目录（成对比较）
outdir = Path("jobs") / cfg["name"]
outdir.mkdir(parents=True, exist_ok=True)
for f in outdir.glob("*.txt"):
    f.unlink()
for host, pl in cfg["placement"].items():
    lines = []
    for c in cfg["configs"]:      # 配置在外层：先把 L0 和反应式基线跑完
        for task in c.get("tasks", {}).get(host, []) if "tasks" in c else pl["tasks"]:   # 配置可单独指定各机器跑哪些任务
            a = (f"--tasks {task} --episodes {c.get('episodes', cfg['episodes'])} --latency-s {c['latency_s']} --wait {c['wait']} "
                 f"--trigger {c['trigger']} --max-steps {cfg['max_steps']} --dataset {c.get('dataset', cfg.get('dataset', 'test'))} "
                 f"--vla-seed {c['vla_seed']}" + (f" {os.path.expandvars(c['args'])}" if c.get("args") else ""))
            lines.append(f"{a} --out {os.path.expandvars(c.get('root', root))}/{c['id']}/{task}")   # 配置可单独指定输出根目录
    workers = [(g, k) for g in pl["gpus"] for k in range(pl["per_gpu"]) if f"gpu{g}_w{k}" not in pl.get("exclude", [])]
    for n, (g, k) in enumerate(workers):
        off = n * len(lines) // len(workers)
        rot = lines[off:] + lines[:off]
        tag = host.split("-")[0].lower()
        (outdir / f"{host}_gpu{g}_w{k}.txt").write_text("\n".join(f"{l}@{tag}w{n}" for l in rot) + "\n")
    print(f"{host}: {len(lines)} lines, {len(workers)} workers")
