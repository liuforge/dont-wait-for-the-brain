#!/usr/bin/env bash
# 一个 worker：在一张 GPU 上起 VLA 服务，然后依次跑作业文件里的每一行（每行是 s15.run 的参数）。
# 用法：bash worker.sh <GPU> <PORT> <JOBFILE>
# 已完成的回合会自动跳过，worker 挂掉后重新执行同一命令即可续跑。
set -uo pipefail
source "$(dirname "$0")/env.sh"
GPU=$1; PORT=$2; JOBS=$3
LOGDIR=$ROOT/logs/workers; mkdir -p "$LOGDIR"
TAG=$(basename "$JOBS" .txt)
start_vla(){ VLA_SEED=$1 bash "$(dirname "$0")/serve_vla.sh" "$GPU" "$PORT" "$LOGDIR/vla_$TAG.log" || exit 1; CUR_SEED=$1; }
stop_vla(){ kill "$(cat "$LOGDIR/vla_$TAG.log.pid")" 2>/dev/null; sleep 8; }
start_vla 42
trap stop_vla EXIT
while IFS= read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  # 作业行可带 --vla-seed N（噪声底线配置）：种子变化时重启 VLA 服务，该参数不传给 s15.run
  seed=42
  if [[ "$line" =~ --vla-seed\ ([0-9]+) ]]; then seed=${BASH_REMATCH[1]}; line=${line/--vla-seed $seed/}; fi
  if [[ "$seed" != "$CUR_SEED" ]]; then stop_vla; start_vla "$seed"; fi
  echo "[worker $TAG] $(date '+%F %T') $line"
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$SIM_PYTHONPATH "$SIM_PYTHON" -m s15.run $line --port "$PORT"
done < "$JOBS"
echo "[worker $TAG] $(date '+%F %T') all jobs done"
