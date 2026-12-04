#!/usr/bin/env bash
# E3 慢规划器：vLLM 起通用 VLM（默认 Qwen3-VL-8B），等到就绪。
# --mm-processor-cache-gb 0：vLLM 0.11.2 多模态缓存在大量重复图片时两端不同步，引擎线程断言失败后静默停摆
# （2026-11-20 19:30 E3 因此 791 个回合超时作废）；关掉缓存。另配 vlm_watchdog.sh 做真实推理探活。用法：bash serve_vlm.sh <GPU> <PORT> <显存占比> <LOG> [模型目录名]
set -uo pipefail
GPU=$1; PORT=$2; UTIL=$3; LOG=$4; M=${5:-Qwen3-VL-8B-Instruct}
V=/root/venv-vllm11
CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 setsid nohup $V/bin/vllm serve ${S15_ROOT:-/mnt/proj/s15}/checkpoints/$M \
  --served-model-name qwen3vl-8B --port "$PORT" --max-model-len 16384 --gpu-memory-utilization "$UTIL" \
  --limit-mm-per-prompt '{"image": 10}' --dtype bfloat16 --mm-processor-cache-gb 0 > "$LOG" 2>&1 < /dev/null &
echo $! > "$LOG.pid"
for i in $(seq 1 120); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null && { echo "[vlm] gpu=$GPU port=$PORT ready"; exit 0; }
  kill -0 "$(cat "$LOG.pid")" 2>/dev/null || { echo "[vlm] died"; grep -v HAMI "$LOG" | tail -8; exit 1; }
  sleep 5
done
echo "[vlm] timeout"; exit 1
