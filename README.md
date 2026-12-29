# Don't Wait for the Brain

**Latency-Aware Plan Prefetching and Re-grounding for Hierarchical VLA Agents**

[Project page](https://liuforge.github.io/dont-wait-for-the-brain/) ·
[Paper (PDF)](website/public/dont-wait-for-the-brain.pdf) ·
[5-minute explainer video](https://liuforge.github.io/dont-wait-for-the-brain/#explainer) ·
[arXiv:2612.41960](https://arxiv.org/abs/2612.41960)

![Teaser](assets/teaser.png)

Hierarchical robot agents pair a slow vision-language planner with a fast vision-language-action (VLA) policy. **PR-deadline**
is a training-free runtime scheduler between the two that decides

1. **when to request** the next plan: as soon as the current subtask could end before a request issued now returns;
2. **how far ahead to plan**: only as far as the planner's lookahead is at least as accurate as asking later, unless waiting
   would miss the deployment's deadline;
3. **how to adopt a cached plan**: keep its text and re-ground its coordinates on the current image.

Experiments run in simulation on [RoboMME](https://github.com/RoboMME/robomme_benchmark) with the MME-VLA (π0.5-based)
policy and injected or measured planner latency.

## Use the scheduler on your own robot

The scheduler is also packaged as a dependency-free Python library, [`nowait`](https://pypi.org/project/nowait/)
(`src/nowait/`), with plain-callable
interfaces for the planner, the grounder and the completion signal, and a command line for offline estimates:

```bash
pip install nowait                              # or `pip install .` from this repository
nowait analyze episodes.jsonl --latency 3 6 20   # how much planner waiting would prefetching remove?
nowait calibrate episodes.jsonl --out tables/    # duration tables for the scheduler
```

See [`src/nowait/README.md`](src/nowait/README.md) for the control-loop API. `tests/test_nowait.py` checks that
its decision rules match the code behind the paper's results on the released tables.

## Layout

| Path | Content |
|---|---|
| `src/nowait/` | Installable scheduler library (wall-clock, background planner calls) and `nowait` command line |
| `src/s15/` | Research code behind the paper: scheduler and evaluation loop: latency injection (`brain.py`), request timing and horizon rules (`prefetch.py`), plan cache, adoption and re-grounding (`loop.py`), completion detector (`detector.py`), planners (`vlm_planner.py`, `synth_planner.py`), grounder (`vlm_grounder.py`), RoboMME adapter (`robomme_io.py`), runner (`run.py`) |
| `tables/` | Calibration tables: subtask-duration quantiles, planner accuracy tables `a(k, j)` and `a_now(k)`, subtask counts |
| `configs/` | Example experiments (oracle plan content; 8B planner) |
| `scripts/` | Model servers, job generation and workers, table builders |
| `tests/` | Unit tests for the scheduling logic (no simulator needed) |
| `website/` | Project page source |

## Setup

The simulator needs Linux with an NVIDIA GPU and Vulkan. Paths are relative to one root directory, `S15_ROOT`, with this
repository cloned as `$S15_ROOT/s15-latency`:

```
$S15_ROOT/
  s15-latency/                 # this repository
  Astra-on-RoboMME/            # https://github.com/bingaochen/Astra-on-RoboMME (VLA serving env, pinned RoboMME submodule)
  robomme_policy_learning/     # https://github.com/RoboMME/robomme_policy_learning (MME-VLA client and prompts)
  checkpoints/
    mme_vla_suite/symbolic-grounded-subgoal/79999   # Hugging Face Yinpei/mme_vla_suite
    Qwen3-VL-8B-Instruct                             # real-planner and grounder experiments (optional)
  runs/                        # outputs
```

Install Astra-on-RoboMME with its pinned `robomme_benchmark` submodule (it provides the VLA-server and simulator Python
environments), then `export S15_ROOT=/path/to/root && source $S15_ROOT/s15-latency/scripts/env.sh`. The script also sets
deterministic XLA flags, so re-running an episode reproduces it step by step.

Unit tests only need Python 3.11: `pip install -r requirements-dev.txt && pytest tests`.

## Running

One episode of PR-deadline at 6 s planner latency with oracle plan text and completion timing (65 s deadline):

```bash
cd $S15_ROOT/s15-latency && source scripts/env.sh
VLA_SEED=42 bash scripts/serve_vla.sh 0 8000 /tmp/vla.log          # VLA server on GPU 0, port 8000
T=$S15_ROOT/s15-latency/tables
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$SIM_PYTHONPATH $SIM_PYTHON -m s15.run \
  --tasks ButtonUnmaskSwap --episodes 5 --latency-s 6 --wait hold --trigger on-done-oracle --max-steps 4000 --port 8000 \
  --prefetch lookup --prefetch-table $T/durations.json --prefetch-q 0 --prefetch-horizon 16 \
  --extra-s-per-subgoal 0.3 --reground-s 0.3 \
  --acc-table $T/acc_oracle.json --now-table $T/now_synth.json --n-table $T/n_tasks.json \
  --deadline-s 65 --out $S15_ROOT/runs/demo
```

Drop the `--prefetch …`, `--acc-table …` and `--deadline-s` switches for the reactive baseline. Each episode appends one JSON
line to `<out>/episodes.jsonl` (success step, holds, planner requests, prefetch outcomes, horizon decisions).

Full experiments: each file in `configs/` lists variants, latencies, seeds and task placement.

```bash
python scripts/make_shared_jobs.py configs/oracle_latency.json   # writes jobs/oracle_latency/<host>_gpu<g>_w<k>.txt
bash scripts/launch_workers.sh oracle_latency                    # one worker (with its own VLA server) per job file
```

Workers skip finished episodes, so a crashed worker can be restarted with the same command. For the 8B planner, first serve
Qwen3-VL-8B-Instruct with `scripts/serve_vlm.sh` (vLLM, port 8300). The tables in `tables/` can be rebuilt from your own
runs with `scripts/build_tables.py`.

## Citation

```bibtex
@article{liu2026dontwait,
  title   = {Don't Wait for the Brain: Latency-Aware Plan Prefetching and Re-grounding for Hierarchical VLA Agents},
  author  = {Liu, Junyan and Peng, Cheng and Hu, Song and Zou, Kun and Huang, Peijie and Zhang, Bowen and Peng, Xiaojiang and Tsoi, Ah Chung},
  journal = {arXiv preprint arXiv:2612.41960},
  year    = {2026}
}
```

## License

MIT (see `LICENSE`), except `website/`, which follows its template's CC BY-SA 4.0 license. RoboMME, MME-VLA,
Astra-on-RoboMME and the Qwen models keep their own licenses and are not redistributed here.
