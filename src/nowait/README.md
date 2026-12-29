# nowait

Latency-aware plan prefetching and re-grounding for hierarchical robot agents: a slow (vision-)language planner writes
subgoals, a fast policy (e.g. a VLA) executes them. `nowait` sits in between, needs no training of either, and decides

1. **when to request** the next plan: as soon as the current subtask could end before a request issued now returns;
2. **how far ahead to plan**: only as far as the planner's lookahead is at least as accurate as asking later, unless
   waiting would miss the deadline (PR-deadline); or by subtask durations alone (PR-duration);
3. **how to adopt a cached plan**: re-ground it on the current image first, because the scene may have changed.

Paper: [arXiv:2612.41960](https://arxiv.org/abs/2612.41960); project page:
<https://liuforge.github.io/dont-wait-for-the-brain/>. The core and the adapters have no
dependencies.

```bash
pip install nowait
```

## Estimate the benefit from your logs (no robot needed)

Write one episode per line with the duration of each subtask in seconds, e.g. from teleoperation or zero-latency rollouts:

```json
{"task": "pick_place", "durations": [3.1, 1.4, 4.2, 2.0]}
```

```bash
nowait analyze episodes.jsonl --latency 1 3 6 20
```

It calibrates duration quantiles on half of each task's episodes, replays the other half and reports how much
planner waiting (as % of execution time) the reactive scheduler and prefetching would incur. It assumes correct plan
content, so it measures the time cost only.

## Use it in a control loop

```python
from nowait import Scheduler, Subgoal, Tables

def planner(obs, req):            # runs in a background thread
    # req.current is None: return the subgoal to execute now (req.num == 1)
    # otherwise: return the req.num subgoals that follow req.current
    return my_vlm.plan(obs, done=[s.text for s in req.done], n=req.num, after=req.current)

def grounder(obs, sg):            # optional: refresh a cached plan's targets on the current image
    return Subgoal(sg.text, {"target": my_grounder.locate(obs, sg.text)})

tables = Tables.from_dir("tables/")                     # from `nowait calibrate`
with Scheduler(planner, tables, task="pick_place", latency=6.0, mode="duration", grounder=grounder) as sched:
    sched.start(robot.observe())
    while not sched.finished:
        obs = robot.observe()
        sg = sched.step(obs, subtask_done=detector(obs))   # never blocks
        robot.hold() if sg is None else robot.act(policy(obs, sg))
```

* `planner` returns `Subgoal`s or plain strings; an empty list ends the episode.
* `subtask_done` is your completion signal (a success detector, a monitor model, or the policy's own flag);
  `watchdog=1.5` additionally advances after 1.5 x the q90 duration if the signal is missed.
* `latency` is a starting estimate; it is updated from measured planner calls (`adapt_latency=True`).

Modes: `"duration"` needs only duration tables. `"deadline"` (PR-deadline, the paper's scheduler) also needs
`deadline=` (s) and accuracy tables: `acc[task]["k{0,1,2}:{j}"]`, the accuracy of the j-th lookahead subgoal requested
during subtask stage k, and `acc_now[task]["k{0,1,2}"]`, the accuracy of asking at the subtask itself, both measured
on validation runs of your planner. `"reactive"` disables prefetching (the baseline).

## Adapters

`nowait.adapters` connects common components without extra dependencies:

```python
from nowait.adapters import OpenAIPlanner, OpenAIGrounder, OpenPIPolicy, LeRobotPolicy

# any OpenAI-compatible endpoint with image input: vLLM, SGLang, LM Studio, Ollama (/v1), hosted APIs
planner  = OpenAIPlanner("http://localhost:8000/v1", "Qwen/Qwen3-VL-8B-Instruct",
                         instruction="put the red cube in the bowl", image_key="image")
grounder = OpenAIGrounder("http://localhost:8000/v1", "Qwen/Qwen3-VL-8B-Instruct",
                          image_key="image", coords="norm1000")      # Qwen3-VL answers in 0-1000 coordinates

policy = OpenPIPolicy(host="localhost", port=8001)    # openpi policy server; subgoal text sent as the prompt
# or: policy = LeRobotPolicy(lerobot_policy)          # SmolVLA, pi0, ...; subgoal text sent as the task

sg = sched.step(obs, subtask_done=detector(obs))
action = None if sg is None else policy(obs, sg)      # drops the old action chunk when the subgoal changes
```

The planner prompt, the reply parser and the grounding prompt are replaceable (`prompt=`, `parse=`); images may be
numpy arrays, PIL images, encoded bytes or file paths. `examples/robot_loop.py` runs the whole loop, with a scripted
planner or a served VLM. The openpi client comes from the official repository:
`pip install "openpi-client @ git+https://github.com/Physical-Intelligence/openpi#subdirectory=packages/openpi-client"`.

## Limits

The scheduler helps when planner latency is long relative to subtasks (seconds, not milliseconds) and when the planner
can know upcoming subgoals; with short latency the re-grounding hold costs about what it saves. Results in the paper
are from simulation (RoboMME); real-robot behaviour depends on your completion signal and grounder.

## Citation

```bibtex
@article{liu2026dontwait,
  title   = {Don't Wait for the Brain: Latency-Aware Plan Prefetching and Re-grounding for Hierarchical VLA Agents},
  author  = {Liu, Junyan and Peng, Cheng and Hu, Song and Zou, Kun and Huang, Peijie and Zhang, Bowen and Peng, Xiaojiang and Tsoi, Ah Chung},
  journal = {arXiv preprint arXiv:2612.41960},
  year    = {2026}
}
```
