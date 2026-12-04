"""命令行入口：在一组任务和回合上跑一个配置，每回合写一行 JSON。可断点续跑。

示例：
    python -m s15.run --tasks StopCube,PickXtimes --episodes 0-49 \
        --latency-s 3 --wait hold --trigger on-done-oracle --port 8011 \
        --out $S15_ROOT/runs/E1/L3_hold
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from .brain import DelayedBrain, LatencyModel
from . import S15_ROOT
from .loop import run_episode
from .triggers import build_trigger


def parse_range(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", required=True)
    p.add_argument("--episodes", default="0-49")
    p.add_argument("--latency-s", type=float, default=0.0)
    p.add_argument("--latency-kind", default="constant", choices=["constant", "lognormal"])
    p.add_argument("--latency-sigma", type=float, default=0.0)
    p.add_argument("--ledger", action="store_true",
                   help="时间账本模式：规划器/定位器/重新定位/VLA 推理按实测挂钟耗时计入仿真时间；--latency-s 只作为调度器的延迟估计")
    p.add_argument("--wait", default="hold", choices=["hold", "continue"])
    p.add_argument("--trigger", default="on-done-oracle")
    p.add_argument("--period", type=int, default=48)
    p.add_argument("--max-steps", type=int, default=4000)
    p.add_argument("--subgoal-field", default="grounded", choices=["grounded", "simple"])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8011)
    p.add_argument("--out", required=True)
    p.add_argument("--save-video", action="store_true")
    p.add_argument("--save-frames", action="store_true", help="逐步保存主视角原图到 frames/<任务>_ep<回合>.npz（画图用）")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warm-start", action="store_true", help="第一次大脑调用不计延迟（开局前已规划好）")
    p.add_argument("--dataset", default="test", choices=["train", "val", "test"],
                   help="回合来源：E1/E2 评测用 test；预测器训练数据用 train，阈值校准用 val")
    p.add_argument("--trace", action="store_true", help="记录轨迹（状态、动作、缩小图像）到 <out>/traces/，用于训练预测器")
    p.add_argument("--trace-stride", type=int, default=4)
    p.add_argument("--prefetch", default="none", choices=["none", "lookup"], help="预测性预取（E2）")
    p.add_argument("--prefetch-table", default=f"{S15_ROOT}/runs/E2predictor/lookup_table.json")
    p.add_argument("--prefetch-q", type=int, default=0, help="用哪个分位数：0=q10（最早触发）、1=q50、2=q90")
    p.add_argument("--prefetch-margin", type=int, default=0, help="触发余量（步）")
    p.add_argument("--prefetch-horizon", default="1", help="一次规划几个子任务：1/2/3 或 adaptive")
    p.add_argument("--extra-s-per-subgoal", type=float, default=0.0,
                   help="一次多规划一个子目标，延迟增加多少秒（本地大脑实测的解码开销）")
    p.add_argument("--max-wait-s", type=float, default=None,
                   help="E2c：预取计划送达后在缓存里最多等几秒，超过作废改为反应式请求（默认不限）")
    p.add_argument("--reground-s", type=float, default=0.0,
                   help="E2c：从缓存采用计划时按当前画面刷新坐标，耗时几秒（期间保持不动；0 = 不刷新）")
    p.add_argument("--reground-hold-only", action="store_true", help="E25 因果对照：采用时照样停 --reground-s，但不刷新坐标")
    p.add_argument("--reground-late", action="store_true", help="切换后才送达的预取计划也先刷新坐标再生效（默认只刷新缓存里的）")
    p.add_argument("--reground-min-age-s", type=float, default=0.0, help="E2c：计划年龄超过几秒才刷新")
    p.add_argument("--acc-table", default=None, help="方案 B：各任务向前第 j 步的规划准确率表（scripts/acc_table.py 生成）")
    p.add_argument("--now-table", default=None, help="截止时间感知视野：各任务在第 k 个子任务当场请求的准确率表（build_tables.py nowtable）")
    p.add_argument("--n-table", default=None, help="截止时间感知视野：各任务子任务个数中位数（build_tables.py ntable）")
    p.add_argument("--deadline-s", type=float, default=None, help="截止时间感知视野：部署要求的完成时限（秒）")
    p.add_argument("--acc-tau", type=float, default=0.0, help="方案 B：只向前规划准确率 ≥ τ 的深度（0 = 不限制）")
    p.add_argument("--planner", default="oracle", choices=["oracle", "predictor", "vlm", "synth"],
                   help="计划内容来源：oracle（环境真值）；predictor（官方微调的 Qwen3-VL-4B 子目标预测器，见 serve_predictor.py）；"
                        "vlm（通用 VLM 给子目标文字、环境定位函数给坐标，E3，见 vlm_planner.py）")
    p.add_argument("--synth-p", type=float, default=1.0, help="E23 合成规划器：当场请求的准确率 p")
    p.add_argument("--synth-decay", type=float, default=1.0, help="E23 合成规划器：每向前多看一个子任务准确率乘以 decay")
    p.add_argument("--predictor-port", type=int, default=8400)
    p.add_argument("--vlm-port", type=int, default=8300)
    p.add_argument("--detector", default=None, help="完成检测器模型（detector.pkl）；给出时不再用环境真值判断子任务完成")
    p.add_argument("--det-theta", type=float, default=0.8)
    p.add_argument("--det-consec", type=int, default=2)
    p.add_argument("--det-suspect-hold", action="store_true", help="检测器起疑（过阈值但未确认）时先停下")
    p.add_argument("--det-watchdog", default=None, help="看门狗时长表（默认用预取查表的 q90）；给 'lookup' 即用 --prefetch-table")
    p.add_argument("--det-watchdog-factor", type=float, default=1.5)
    p.add_argument("--hybrid-theta-low", type=float, default=None,
                   help="与 --detector、--monitor-port-base 同用：本体检测器概率 ≥ 该值时问一次视觉监视器确认（混合检测器）")
    p.add_argument("--hybrid-cooldown", type=int, default=16, help="混合检测器：监视器否认后多少步内不再问")
    p.add_argument("--monitor-port-base", type=int, default=None,
                   help="对比基线：用 Astra 完成监视器判定子任务完成（serve_monitor.py，端口 = 该值 + 本 worker 的 GPU 号）")
    p.add_argument("--grounder", default="sim", choices=["sim", "vlm", "noise"],
                   help="坐标来源：sim = 仿真器分割（默认）；vlm = 通用 VLM 按子目标文字定位（评审意见 1，vlm_grounder.py）")
    p.add_argument("--ground-noise-px", type=float, default=0.0, help="E25：--grounder noise 时每轴高斯噪声 σ（像素）")
    p.add_argument("--grounder-port", type=int, default=8300)
    p.add_argument("--grounder-prompt", default="v1", choices=["v1", "v2", "v3", "v4"])
    p.add_argument("--grounder-shadow", action="store_true", help="定位器照常调用并记录，但控制仍用仿真器坐标（校准 / 误差统计）")
    p.add_argument("--vlm-model", default="qwen3vl-8B")
    p.add_argument("--vlm-vocab", default=None, help="规划器子目标模板表（默认 vlm_planner.VOCAB；新任务用 scripts/dump_vocab.py 合并出的表）")
    p.add_argument("--planner-model", default=None, help="规划器用的模型名（默认同 --vlm-model；定位器仍用 --vlm-model）")
    p.add_argument("--think-budget", type=int, default=0,
                   help="推理型规划器的思考 token 上限：到上限仍没结束思考就截断、补 </think> 强制作答（0 = 不用）")
    args = p.parse_args()

    if args.prefetch == "lookup" and not Path(args.prefetch_table).exists():
        sys.exit(f"[s15] prefetch table not found: {args.prefetch_table}")  # 先失败，别让每个回合都报错

    from . import robomme_io  # noqa: F401  父进程预先导入（约 5 s），fork 出的子进程直接复用

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = vars(args) | {"git": git_commit(), "host": platform.node(), "started": time.strftime("%F %T")}
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    results = out / "episodes.jsonl"
    # 帮手 worker：--out <配置>/<任务>@<标签> 写自己的文件（避免两个进程往同一文件追加），
    # 已完成集合和回合认领都以去掉 @ 后缀的主目录为准，两边按回合互相让开。
    main_dir = out.with_name(out.name.split("@")[0])
    claims = main_dir / ".claims"
    claims.mkdir(parents=True, exist_ok=True)
    done = set()
    for f in [main_dir / "episodes.jsonl", *main_dir.parent.glob(main_dir.name + "@*/episodes.jsonl")]:
        if f.exists():
            for line in f.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    done.add((r["task"], r["episode"]))

    # 每个回合在 fork 出的子进程里跑：HAMI vGPU 上 SAPIEN 释放 CUDA-Vulkan 共享缓冲区会让进程崩溃，
    # 所以子进程写完结果直接 os._exit，不走析构；显存由系统回收。父进程只负责调度，不碰 GPU。
    ctx = multiprocessing.get_context("fork")
    for task in args.tasks.split(","):
        for ep_id in parse_range(args.episodes):
            if (task, ep_id) in done:
                continue
            try:  # mkdir 在 NFS 上是原子的；认领目录不删，进程被杀导致的残留认领在收尾检查时清理
                (claims / f"{task}_{ep_id}").mkdir()
            except FileExistsError:
                continue
            proc = ctx.Process(target=_episode_child, args=(args, task, ep_id, results))
            proc.start()
            proc.join()
            if proc.exitcode == EXIT_NO_EPISODE:
                continue
            if proc.exitcode != 0:
                rec = {"task": task, "episode": ep_id, "flag": "error", "error": f"child exit {proc.exitcode}"}
                with results.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[s15] {task} ep{ep_id} child crashed exit={proc.exitcode}", flush=True)


EXIT_NO_EPISODE = 3


def _episode_child(args, task: str, ep_id: int, results: Path) -> None:
    from .robomme_io import MMEVLA, RoboMMEEnv  # 只在服务器上可用

    try:
        env = RoboMMEEnv(task, str(results.parent / "videos"), max_steps=args.max_steps, dataset=args.dataset)
        if ep_id >= env.num_episodes:
            os._exit(EXIT_NO_EPISODE)
        env.make(ep_id)
        freq = env.control_freq
        brain = DelayedBrain(LatencyModel.from_seconds(args.latency_s, freq, args.latency_kind, args.latency_sigma),
                             seed=args.seed * 100003 + ep_id, warm_start=args.warm_start)
        trigger = build_trigger(args.trigger, args.period, seed=args.seed * 100003 + ep_id)
        recorder = None
        if args.save_frames:
            from .trace import FrameRecorder
            recorder = FrameRecorder()
        elif args.save_video:
            from utils import RolloutRecorder  # 上游
            recorder = RolloutRecorder(results.parent / "videos", task, fps=30)
        elif args.trace:
            from .trace import TraceRecorder
            recorder = TraceRecorder(stride=args.trace_stride)
        prefetcher = None
        if args.prefetch == "lookup":
            from .prefetch import LookupPrefetcher
            prefetcher = LookupPrefetcher.load(args.prefetch_table, brain.latency.steps, args.prefetch_q, args.prefetch_margin,
                                               horizon=args.prefetch_horizon,
                                               extra_steps_per_subgoal=round(args.extra_s_per_subgoal * freq),
                                               max_wait=None if args.max_wait_s is None else round(args.max_wait_s * freq),
                                               reground_steps=round(args.reground_s * freq),
                                               reground_min_age=round(args.reground_min_age_s * freq),
                                               reground_late=args.reground_late,
                                               reground_hold_only=args.reground_hold_only,
                                               acc_table=json.loads(Path(args.acc_table).read_text()) if args.acc_table else None,
                                               acc_tau=args.acc_tau,
                                               now_table=json.loads(Path(args.now_table).read_text()) if args.now_table else None,
                                               n_table=json.loads(Path(args.n_table).read_text()) if args.n_table else None,
                                               deadline=None if args.deadline_s is None else round(args.deadline_s * freq))
        planner = None
        if args.planner == "predictor":
            from .predictor_brain import PredictorClient, RealPlanner
            planner = RealPlanner(PredictorClient(port=args.predictor_port), subgoal_field=args.subgoal_field)
        elif args.planner == "vlm":
            from .vlm_planner import VLMPlanner
            planner = VLMPlanner(env, task, port=args.vlm_port, model=args.planner_model or args.vlm_model, field=args.subgoal_field,
                                 think_budget=args.think_budget, **({"vocab_path": args.vlm_vocab} if args.vlm_vocab else {}))
        elif args.planner == "synth":
            from .synth_planner import SynthPlanner
            planner = SynthPlanner(env, task, ep_id, p=args.synth_p, decay=args.synth_decay, seed=args.seed,
                                   field=args.subgoal_field, **({"vocab_path": args.vlm_vocab} if args.vlm_vocab else {}))
        detector = None
        if args.detector:
            from .detector import OnlineDetector
            wd = None
            if args.det_watchdog:
                wd = json.loads(Path(args.prefetch_table if args.det_watchdog == "lookup" else args.det_watchdog).read_text())
            detector = OnlineDetector.load(args.detector, args.det_theta, args.det_consec, suspect_hold=args.det_suspect_hold,
                                           watchdog=wd, watchdog_factor=args.det_watchdog_factor)
        if args.monitor_port_base is not None:
            from .monitor_detector import HybridDetector, MonitorDetector
            monitor = MonitorDetector.from_port_base(args.monitor_port_base)
            if args.hybrid_theta_low is not None:
                assert detector is not None, "--hybrid-theta-low 需要同时给 --detector"
                detector = HybridDetector(detector, monitor, args.hybrid_theta_low, args.hybrid_cooldown)
            else:
                detector = monitor
        grounder = None
        if args.grounder == "vlm":
            from .vlm_grounder import VLMGrounder
            grounder = VLMGrounder(port=args.grounder_port, model=args.vlm_model, shadow=args.grounder_shadow,
                                   prompt=args.grounder_prompt)
            if planner is not None:
                planner.grounder = grounder
        elif args.grounder == "noise":
            from .vlm_grounder import NoiseGrounder
            grounder = NoiseGrounder(args.ground_noise_px, key=(args.seed, task, ep_id))
            if planner is not None:
                planner.grounder = grounder
        vla = MMEVLA(args.host, args.port)
        t0 = time.time()
        try:
            rec = run_episode(env, vla, brain, trigger, args.wait, args.max_steps,
                              subgoal_field=args.subgoal_field, recorder=recorder,
                              prefetcher=prefetcher, task=task, planner=planner, detector=detector,
                              grounder=grounder if planner is None else None,
                              ledger_freq=freq if args.ledger else None).to_dict()
        except Exception as e:  # 回合内异常：记录为 error，不中断整批
            rec = {"flag": "error", "error": repr(e)}
        if grounder is not None:
            rec["grounder"] = grounder.log
        if prefetcher is not None and getattr(prefetcher, "decisions", None):
            rec["horizon_decisions"] = prefetcher.decisions
        if planner is not None and getattr(planner, "llm", None):
            rec["planner_llm"] = planner.llm
        if detector is not None and hasattr(detector, "stats"):
            rec["monitor"] = detector.stats()
            detector.close()
        rec |= {"task": task, "episode": ep_id, "dataset": args.dataset, "wall_s": round(time.time() - t0, 1),
                "control_freq": freq, "latency_steps": brain.latency.steps,
                "difficulty": getattr(env.runner, "difficulty", None)}
        if args.save_frames and rec.get("flag") != "error":
            fdir = results.parent / "frames"
            fdir.mkdir(exist_ok=True)
            recorder.save(fdir / f"{task}_ep{ep_id}.npz")
        if args.save_video and rec.get("flag") != "error":
            recorder.save_video(f"{task}_ep{ep_id}_{rec['flag']}.mp4")
        if args.trace and rec.get("flag") != "error":
            tdir = results.parent / "traces"
            tdir.mkdir(exist_ok=True)
            recorder.save(tdir / f"{task}_ep{ep_id}.npz", rec["switches"],
                          {"flag": rec["flag"], "success_step": rec.get("success_step"), "dataset": args.dataset,
                           "requests": [c["t_request"] for c in rec.get("calls", [])]})   # 延迟切换数据：何时真正换了子目标
        with results.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[s15] {task} ep{ep_id} {rec['flag']} steps={rec.get('steps')} "
              f"calls={len(rec.get('calls', []))} hold={rec.get('hold_steps')} {rec['wall_s']}s", flush=True)
    except BaseException as e:
        print(f"[s15] {task} ep{ep_id} setup error: {e!r}", flush=True)
        sys.stdout.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
