# 公共环境变量：source $S15_ROOT/s15-latency/scripts/env.sh（S15_ROOT 默认是我们服务器上的位置）
export S15_ROOT=${S15_ROOT:-/mnt/proj/s15}
export ROOT=$S15_ROOT
export REPO=$ROOT/Astra-on-RoboMME
export VLA_PYTHON=$REPO/.venv/bin/python
export SIM_PYTHON=$REPO/third_party/robomme_benchmark/.venv/bin/python
export VLA_CHECKPOINT=$ROOT/checkpoints/mme_vla_suite/symbolic-grounded-subgoal/79999
export RPL_EXAMPLES=$ROOT/robomme_policy_learning/examples/robomme
export OPENPI_DATA_HOME=$ROOT/.cache/openpi
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HOME=$ROOT/.cache/huggingface
export XLA_PYTHON_CLIENT_PREALLOCATE=false   # VLA 和仿真同卡时不要让 JAX 吃满显存
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
# 仿真端：上游 RoboMME 代码 + 我们的框架 + 锁定版本的 benchmark
export SIM_PYTHONPATH=$ROOT/s15-latency/src:$RPL_EXAMPLES:$REPO/packages/openpi-client/src:$REPO/third_party/robomme_benchmark/src
# VLA 服务重启之间结果一致（2026-11-17 实测：默认设置下 XLA 自动调优会让不同次启动的轨迹相差 1 步，
# StopCube 这类时间敏感任务成败会翻转；开这两项后 3 次重启逐回合一致，且省掉启动时的自动调优）
export XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0"
