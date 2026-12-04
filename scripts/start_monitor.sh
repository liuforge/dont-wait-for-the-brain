#!/usr/bin/env bash
# 用法：bash start_monitor.sh <GPU> <PORT>
GPU=$1; PORT=$2; LOG=/tmp/monitor_$PORT.log
cd /tmp
CUDA_VISIBLE_DEVICES=$GPU IMAGE_MAX_TOKEN_NUM=128 PYTHONPATH=${S15_ROOT:-/mnt/proj/s15}/Astra-on-RoboMME/examples/champ \
  setsid nohup ${PRED_VENV:-/root/venv-pred}/bin/python ${S15_ROOT:-/mnt/proj/s15}/s15-latency/scripts/serve_monitor.py --port "$PORT" > "$LOG" 2>&1 < /dev/null &
for i in $(seq 90); do grep -q "ready" "$LOG" && { echo "[monitor] gpu=$GPU port=$PORT ready"; exit 0; }; sleep 5; done
echo "[monitor] gpu=$GPU port=$PORT FAILED"; tail -5 "$LOG"; exit 1
