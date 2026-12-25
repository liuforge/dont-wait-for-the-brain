"""Command line: ``dontwait analyze`` (offline waiting estimate) and ``dontwait calibrate`` (duration tables)."""
from __future__ import annotations

import argparse
import sys

from . import __version__
from .analyze import analyze, calibrate, load_episodes


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dontwait", description=__doc__)
    p.add_argument("--version", action="version", version=f"dontwait {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="estimate planner waiting from logged subtask durations")
    a.add_argument("episodes", help='JSONL, one episode per line: {"task": ..., "durations": [s, s, ...]}')
    a.add_argument("--latency", type=float, nargs="+", default=[1, 3, 6, 20], help="planner latencies (s)")
    a.add_argument("--horizon", choices=["1", "all"], default="1", help="subgoals per prefetch request")
    a.add_argument("--reground", type=float, default=0.3, help="hold for re-grounding a cached plan (s)")
    a.add_argument("--extra-per-subgoal", type=float, default=0.3, help="extra planner time per subgoal (s)")
    a.add_argument("--no-holdout", action="store_true", help="calibrate and replay on the same episodes")

    c = sub.add_parser("calibrate", help="write duration tables (q10/q50/q90 per subtask) from logged episodes")
    c.add_argument("episodes")
    c.add_argument("--out", required=True, help="output directory")
    c.add_argument("--min-count", type=int, default=3, help="minimum samples per (task, subtask)")

    args = p.parse_args(argv)
    eps = load_episodes(args.episodes)
    if args.cmd == "analyze":
        rows = analyze(eps, args.latency, args.horizon, args.reground, args.extra_per_subgoal,
                       holdout=not args.no_holdout)
        print(f"{len(eps)} episodes, {rows[0].episodes} replayed"
              + ("" if args.no_holdout else " (other half used for calibration)")
              + f"; prefetch horizon = {args.horizon}")
        print(f"{'latency':>8}  {'reactive wait':>14}  {'prefetch wait':>14}  {'removed':>8}")
        for r in rows:
            print(f"{r.latency:>7g}s  {r.reactive_pct:>13.1f}%  {r.prefetch_pct:>13.1f}%  {r.removed_pct:>7.1f}%")
        print("waiting as % of execution time; assumes correct plan content (time cost only)")
    else:
        tables = calibrate(eps, args.min_count)
        tables.save(args.out)
        n = sum(len(v) for v in tables.durations.values())
        print(f"wrote {args.out}/durations.json and n_subtasks.json: {len(tables.durations)} tasks, {n} subtasks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
