"""对比基线：Stanford Astra-on-RoboMME 的子任务完成监视器（Qwen3-VL-4B + V6 LoRA checkpoint-2246），HTTP 接口。

与上游 examples/champ/runner.py 的 Monitor 一致：ms-swift PtEngine、bf16、temperature 0、最多 8 token、
patch-embed 补丁（train_entry.patch_embed_forward）、IMAGE_MAX_TOKEN_NUM=128；提示词与图像顺序直接调用上游
input_contract.build_input（8 帧前视图 stride 3 + 子目标开始时的前视图 + 当前腕部图）。
差异：本环境没有 FlashAttention 2，用 sdpa（数值略有差异，与 serve_predictor.py 相同的处理）。

用法（/root/venv-pred）：
    CUDA_VISIBLE_DEVICES=0 IMAGE_MAX_TOKEN_NUM=128 PYTHONPATH=$REPO/examples/champ /root/venv-pred/bin/python scripts/serve_monitor.py --port 8500
请求 POST /monitor：{"task", "goal", "subgoal", "images": [10 个 PNG 路径，顺序同 build_input]}
返回：{"pred": bool, "raw", "latency_s"}
"""
import argparse
import json
import os
os.environ.setdefault("S15_ROOT", "/mnt/proj/s15")   # 默认数据根；其他环境设 S15_ROOT
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, default=8500)
p.add_argument("--base", default=os.path.expandvars("${S15_ROOT}/checkpoints/Qwen3-VL-4B-Instruct"))
p.add_argument("--adapter", default=os.path.expandvars("${S15_ROOT}/checkpoints/Astra-on-RoboMME-Monitor"))
p.add_argument("--attn", default="sdpa", help="上游用 flash_attention_2；本环境没装，用 sdpa")
a = p.parse_args()
os.environ.setdefault("IMAGE_MAX_TOKEN_NUM", "128")

import torch  # noqa: E402
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed  # noqa: E402

from input_contract import build_input, parse_answer  # noqa: E402  上游提示词与图像顺序


def patch_embed_forward(self, hidden_states):   # 上游 train_entry.patch_embed_forward 原样
    weight = self.proj.weight
    return torch.nn.functional.linear(hidden_states.to(weight.dtype).reshape(-1, weight[0].numel()),
                                      weight.flatten(1), self.proj.bias)


Qwen3VLVisionPatchEmbed.forward = patch_embed_forward
from swift.llm import InferRequest, PtEngine, RequestConfig  # noqa: E402

engine = PtEngine(a.base, adapters=[a.adapter], torch_dtype=torch.bfloat16, model_type="qwen3_vl",
                  attn_impl=a.attn, device_map={"": 0}, max_batch_size=1)
config = RequestConfig(max_tokens=8, temperature=0)
lock = threading.Lock()
print(f"[monitor] ready on :{a.port}", flush=True)


def monitor(req: dict) -> dict:
    imgs = req["images"]
    assert len(imgs) == 10, len(imgs)
    sample = build_input(req["task"], req["goal"], req["subgoal"], imgs[:8], imgs[8], imgs[9])
    with lock:
        t0 = time.perf_counter()
        raw = engine.infer([InferRequest(**sample)], request_config=config)[0].choices[0].message.content
        dt = time.perf_counter() - t0
    try:
        pred = parse_answer(raw)
    except ValueError:
        pred = False   # 上游把非 true/false 记为错误；这里按"未完成"处理并在 raw 里保留原文
    return {"pred": pred, "raw": raw, "latency_s": round(dt, 4)}


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            res, code = monitor(body), 200
        except Exception as e:  # noqa: BLE001
            res, code = {"error": repr(e)}, 500
        data = json.dumps(res).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
