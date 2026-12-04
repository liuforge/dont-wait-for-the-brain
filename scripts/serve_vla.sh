#!/usr/bin/env bash
# 在指定 GPU 上启动 MME-VLA（GroundSG π0.5）推理服务，等端口就绪后返回。
# 用法：[VLA_SEED=42] bash serve_vla.sh <GPU> <PORT> <LOGFILE>
set -euo pipefail
source "$(dirname "$0")/env.sh"
GPU=$1; PORT=$2; LOG=$3
cd "$REPO"
CUDA_VISIBLE_DEVICES=$GPU setsid nohup "$VLA_PYTHON" scripts/serve_policy.py \
  --port="$PORT" --seed="${VLA_SEED:-42}" policy:checkpoint --policy.config=mme_vla_suite \
  --policy.dir="$VLA_CHECKPOINT" > "$LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$LOG.pid"
for _ in $(seq 360); do
  kill -0 "$PID" 2>/dev/null || { echo "VLA server died, see $LOG"; tail -20 "$LOG"; exit 1; }
  if (exec 3<>/dev/tcp/127.0.0.1/"$PORT") 2>/dev/null; then echo "VLA ready gpu=$GPU port=$PORT pid=$PID"; exit 0; fi
  sleep 5
done
kill "$PID" 2>/dev/null; echo "VLA startup timeout"; exit 1   # 超时也要收掉服务，否则成孤儿占端口和 HAMI 共享区（2026-12-02 5090）
