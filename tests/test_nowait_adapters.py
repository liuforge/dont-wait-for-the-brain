"""Adapters: OpenAI-compatible planner/grounder against a local fake server; openpi/LeRobot with fake policies."""
import base64
import json
import struct
import sys
import threading
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nowait import PlanRequest, Subgoal  # noqa: E402
from nowait.adapters import LeRobotPolicy, OpenAIGrounder, OpenAIPlanner, OpenPIPolicy, parse_subgoals  # noqa: E402
from nowait.adapters import images  # noqa: E402


@pytest.fixture
def server():
    """Fake /v1/chat/completions: records requests, answers with the next queued reply."""
    state = {"requests": [], "replies": []}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
            out = json.dumps({"choices": [{"message": {"content": state["replies"].pop(0)}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{httpd.server_port}/v1"
    yield state
    httpd.shutdown()


IMG = np.zeros((48, 64, 3), np.uint8)
IMG[10:20, 30:40] = (255, 0, 0)


def _decode_png(data: bytes) -> np.ndarray:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", data[16:24])
    pos, idat = 8, b""
    while pos < len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        if data[pos + 4:pos + 8] == b"IDAT":
            idat += data[pos + 8:pos + 8 + n]
        pos += 12 + n
    raw = zlib.decompress(idat)
    rows = [raw[i * (w * 3 + 1) + 1:(i + 1) * (w * 3 + 1)] for i in range(h)]
    return np.frombuffer(b"".join(rows), np.uint8).reshape(h, w, 3)


def test_png_roundtrip_and_size():
    data, mime = images.encode(IMG)
    assert mime == "image/png" and np.array_equal(_decode_png(data), IMG)
    assert images.size(IMG) == (64, 48) and images.size(data) == (64, 48)
    assert images.to_data_url(b"\xff\xd8jpeg").startswith("data:image/jpeg;base64,")


def test_parse_subgoals():
    assert parse_subgoals("1. pick the cube\n2) place it\n- press button", 3) == ["pick the cube", "place it",
                                                                                   "press button"]
    assert parse_subgoals("DONE", 2) == [] and parse_subgoals("", 1) == []
    assert parse_subgoals("Step 1: open drawer\nDONE", 3) == ["open drawer"]


def test_planner_reactive_and_prefetch(server):
    server["replies"] += ["<think>hmm</think>pick up the red cube", "1. place the cube in the bowl\n2. press the button"]
    p = OpenAIPlanner(server["url"], "qwen", instruction="put the red cube in the bowl", api_key="k",
                      image_key="image")
    out = p({"image": IMG}, PlanRequest(index=0, num=1, current=None, done=[]))
    assert [s.text for s in out] == ["pick up the red cube"]
    cur = Subgoal("pick up the red cube", index=0)
    out = p({"image": [IMG, IMG]}, PlanRequest(index=1, num=2, current=cur, done=[]))
    assert [s.text for s in out] == ["place the cube in the bowl", "press the button"]
    r0, r1 = server["requests"]
    assert r0["path"] == "/v1/chat/completions" and r0["auth"] == "Bearer k" and r0["body"]["model"] == "qwen"
    parts = r0["body"]["messages"][0]["content"]
    assert parts[0]["type"] == "image_url" and parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
    url = parts[0]["image_url"]["url"].split(",", 1)[1]
    assert np.array_equal(_decode_png(base64.b64decode(url)), IMG)
    assert "What should the robot do now" in parts[-1]["text"]
    parts1 = r1["body"]["messages"][0]["content"]
    assert sum(p["type"] == "image_url" for p in parts1) == 2
    assert "currently executing: pick up the red cube" in parts1[-1]["text"] and "next 2 subgoal" in parts1[-1]["text"]


def test_grounder_norm1000_and_failure(server):
    server["replies"] += ["[500, 250]", "I cannot see it"]
    g = OpenAIGrounder(server["url"], "qwen", coords="norm1000", api_key="")
    sg = g(IMG, Subgoal("pick up the red cube", {"target": (1, 1)}, 2))
    assert sg.data["target"] == (32.0, 12.0) and sg.index == 2 and "ground_failed" not in sg.data
    sg2 = g(IMG, sg)
    assert sg2.data["target"] == (32.0, 12.0) and sg2.data["ground_failed"]
    assert server["requests"][0]["auth"] is None


def test_openpi_policy_chunks_and_resets_on_new_subgoal():
    class Client:
        def __init__(self):
            self.calls = []

        def infer(self, obs):
            self.calls.append(obs["prompt"])
            return {"actions": [f"{obs['prompt']}-{i}" for i in range(3)]}

    c = Client()
    pol = OpenPIPolicy(client=c)
    a = Subgoal("pick", index=0)
    assert [pol({"img": 0}, a) for _ in range(4)] == ["pick-0", "pick-1", "pick-2", "pick-0"]
    assert pol({}, Subgoal("place", index=1)) == "place-0"            # new subgoal: chunk dropped
    assert pol({}, Subgoal("place", {"target": (3, 4)}, 1)) == "place-0"   # re-grounded: new chunk
    assert c.calls == ["pick", "pick", "place", "place"]


def test_lerobot_policy_sets_task_and_resets():
    class Pol:
        def __init__(self):
            self.resets, self.batches = 0, []

        def reset(self):
            self.resets += 1

        def select_action(self, batch):
            self.batches.append(batch)
            return len(self.batches)

    p = Pol()
    lp = LeRobotPolicy(p)
    s = Subgoal("open the drawer", index=0)
    lp({"observation.state": 1}, s)
    lp({"observation.state": 2}, s)
    lp({"observation.state": 3}, Subgoal("close the drawer", index=1))
    assert p.resets == 2 and p.batches[0]["task"] == ["open the drawer"] and p.batches[2]["task"] == ["close the drawer"]
