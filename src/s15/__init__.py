import os as _os

# 数据、模型与运行目录的根；默认是我们服务器上的位置，其他环境设 S15_ROOT 即可
S15_ROOT = _os.environ.get("S15_ROOT", "/mnt/proj/s15")
