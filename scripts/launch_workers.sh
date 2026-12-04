#!/usr/bin/env bash
# 在本机启动某个实验的全部 worker（作业文件由 make_shared_jobs.py 生成在 jobs/<实验>/）。
# 用法：bash launch_workers.sh <实验名，如 E1> [主机前缀，如 A800-2]（作业分布在多台机器上时，只启动本机的）
# 每个作业文件 <host>_gpu<G>_w<K>.txt 起一个 worker，端口 8000 + 10*G + K。
set -euo pipefail
source "$(dirname "$0")/env.sh"
EXP=$1; HOSTP=${2:-}
JOBDIR=$ROOT/s15-latency/jobs/$EXP
mkdir -p "$ROOT/logs/workers"
host=$(hostname)
shopt -s nullglob
files=("$JOBDIR"/${HOSTP}*_gpu*_w*.txt)
(( ${#files[@]} )) || { echo "no job files matching $JOBDIR/${HOSTP}*_gpu*_w*.txt (generate them with scripts/make_shared_jobs.py)"; exit 1; }
for f in "${files[@]}"; do
  b=$(basename "$f" .txt)
  g=$(sed -E 's/.*_gpu([0-9]+).*/\1/' <<< "$b"); k=$(sed -E 's/.*_w([0-9]+)$/\1/' <<< "$b")
  port=$((8000 + 10 * g + k)); [[ "$b" =~ _(offload|check)_ ]] && port=$((port + 5))   # 同卡的附加 worker 错开端口
  # 端口已被占用（另一批实验的同号 worker 在跑）就拒绝启动：否则 worker 会误连到别人的 VLA 服务、回合互相污染（2026-11-25 E14/E16）
  if (exec 3<>/dev/tcp/127.0.0.1/"$port") 2>/dev/null; then echo "port $port busy (another worker gpu=$g w=$k running?) — refusing to start $b" >&2; exit 1; fi
  setsid nohup bash "$ROOT/s15-latency/scripts/worker.sh" "$g" "$port" "$f" \
    > "$ROOT/logs/workers/${EXP}_gpu${g}_w${k}.log" 2>&1 < /dev/null &
  echo "started gpu=$g w=$k port=$port jobs=$(grep -c . "$f")"
  sleep 2
done
