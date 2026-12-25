"""End-to-end example: nowait.Scheduler with an OpenAI-compatible VLM as planner and grounder, on a toy "robot".

Without arguments it uses a scripted planner with an artificial 3 s delay, so it runs anywhere:

    python examples/robot_loop.py

With a served VLM (e.g. ``vllm serve Qwen/Qwen3-VL-8B-Instruct``):

    python examples/robot_loop.py --base-url http://localhost:8000/v1 --model Qwen/Qwen3-VL-8B-Instruct --image scene.png

The toy robot needs 2 s of execution per subgoal; replace ``observe``, ``subtask_done`` and the policy call with your
robot's camera, completion detector and VLA.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nowait import PlanRequest, Scheduler, Subgoal, Tables  # noqa: E402
from nowait.adapters import OpenAIGrounder, OpenAIPlanner  # noqa: E402

STEPS = ["pick up the red cube", "place it in the bowl", "press the button"]


def scripted_planner(obs, req: PlanRequest):
    time.sleep(3.0)                                    # a slow planner
    return STEPS[req.index:req.index + req.num]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url")
    ap.add_argument("--model")
    ap.add_argument("--image", help="camera image for the VLM (PNG/JPEG)")
    ap.add_argument("--mode", default="duration", choices=["duration", "reactive"])
    args = ap.parse_args()

    if args.base_url:
        image = Path(args.image).read_bytes()
        planner = OpenAIPlanner(args.base_url, args.model, instruction="put the red cube in the bowl, then press the button")
        grounder = OpenAIGrounder(args.base_url, args.model, coords="norm1000")
        observe = lambda: image                                    # noqa: E731
        latency = 3.0
    else:
        planner, grounder, observe, latency = scripted_planner, None, (lambda: None), 3.0

    # duration quantiles of each subtask (s): normally from `nowait calibrate`
    tables = Tables(durations={"demo": {k: (1.6, 2.0, 2.6) for k in range(len(STEPS))}})
    t0 = time.monotonic()
    with Scheduler(planner, tables, "demo", latency=latency, mode=args.mode, grounder=grounder) as s:
        s.start(observe())
        progress, last = 0.0, None
        while not s.finished and len(s.done) < len(STEPS) and time.monotonic() - t0 < 120:
            done = progress >= 2.0
            sg = s.step(observe(), subtask_done=done)
            if done:
                progress = 0.0
            if sg is not None and (last is None or sg.index != last.index or sg.data != last.data):
                print(f"{time.monotonic() - t0:5.1f}s  execute #{sg.index}: {sg.text}  {sg.data or ''}")
                last = sg
            if sg is not None and not done:
                progress += 0.05                       # the policy runs one control step
            time.sleep(0.05)
        print(f"finished {len(s.done)} subgoals in {time.monotonic() - t0:.1f}s ({args.mode}); "
              f"requests: {sum(e['event'] == 'request' for e in s.events)}")


if __name__ == "__main__":
    main()
