"""Planner and grounder backed by any OpenAI-compatible chat API with image input.

Works with vLLM, SGLang, LM Studio, Ollama (``/v1``) and hosted APIs. Uses only the standard library.

    planner = OpenAIPlanner("http://localhost:8000/v1", "Qwen3-VL-8B-Instruct", instruction="put the cube in the bowl")
    grounder = OpenAIGrounder("http://localhost:8000/v1", "Qwen3-VL-8B-Instruct", coords="norm1000")
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any, Callable, Optional, Sequence

from ..scheduler import PlanRequest, Subgoal
from . import images

_THINK = re.compile(r"<think>.*?</think>", re.S)
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)]|step\s*\d+[:.)]?)\s*", re.I)


def chat(base_url: str, model: str, messages: list[dict], api_key: Optional[str] = None, max_tokens: int = 256,
         temperature: float = 0.0, timeout: float = 120.0, extra_body: Optional[dict] = None) -> str:
    """One chat completion; returns the message text with any <think> block removed."""
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    body |= extra_body or {}
    headers = {"Content-Type": "application/json"}
    key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    text = out["choices"][0]["message"].get("content") or ""
    return _THINK.sub("", text).strip()


def _images(obs: Any, image_key: Optional[str]) -> list[Any]:
    img = obs[image_key] if image_key is not None else obs
    if img is None:
        return []
    return list(img) if isinstance(img, (list, tuple)) else [img]


def default_prompt(instruction: str, req: PlanRequest) -> str:
    done = "; ".join(s.text for s in req.done) or "none"
    head = f"Task: {instruction}\nCompleted subgoals: {done}.\n"
    if req.current is None:
        return head + ("What should the robot do now? Reply with one short imperative subgoal on a single line, "
                       "or DONE if the task is complete.")
    return head + (f"The robot is currently executing: {req.current.text}\n"
                   f"List the next {req.num} subgoal(s) after it, one per line, in order. If fewer remain, list only "
                   "those; if none remain, reply DONE.")


def parse_subgoals(text: str, num: int) -> list[str]:
    """One subgoal per line; strips bullets and numbering; DONE (or nothing) means no subgoals left."""
    lines = [_BULLET.sub("", ln).strip().strip('"') for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    if not lines or lines[0].rstrip(".").upper() == "DONE":
        return []
    return [ln for ln in lines if ln.rstrip(".").upper() != "DONE"][:num]


class OpenAIPlanner:
    """Planner for ``nowait.Scheduler``: asks a vision-language model for the next subgoal(s).

    Args:
        base_url: API root including ``/v1``.
        model: served model name.
        instruction: the task instruction given to the robot.
        image_key: if observations are dicts, the key of the image (or list of images) to send; None sends ``obs``.
        prompt: ``prompt(instruction, request) -> str``; replace to use your own planner prompt.
        system: optional system message.
    """

    def __init__(self, base_url: str, model: str, instruction: str, *, api_key: Optional[str] = None,
                 image_key: Optional[str] = None, prompt: Callable[[str, PlanRequest], str] = default_prompt,
                 system: Optional[str] = None, parse: Callable[[str, int], list[str]] = parse_subgoals,
                 max_tokens: int = 256, temperature: float = 0.0, timeout: float = 120.0,
                 extra_body: Optional[dict] = None):
        self.base_url, self.model, self.instruction = base_url, model, instruction
        self.api_key, self.image_key, self.prompt, self.system, self.parse = api_key, image_key, prompt, system, parse
        self.kw = dict(max_tokens=max_tokens, temperature=temperature, timeout=timeout, extra_body=extra_body)

    def messages(self, obs: Any, req: PlanRequest) -> list[dict]:
        content = [{"type": "image_url", "image_url": {"url": images.to_data_url(im)}}
                   for im in _images(obs, self.image_key)]
        content.append({"type": "text", "text": self.prompt(self.instruction, req)})
        msgs = [{"role": "system", "content": self.system}] if self.system else []
        return msgs + [{"role": "user", "content": content}]

    def __call__(self, obs: Any, req: PlanRequest) -> list[Subgoal]:
        text = chat(self.base_url, self.model, self.messages(obs, req), self.api_key, **self.kw)
        return [Subgoal(s) for s in self.parse(text, req.num)]


def default_ground_prompt(target: str) -> str:
    return (f'Robot instruction: "{target}". Locate the object the robot must act on in the image. '
            "Reply only with its center point as [x, y].")


class OpenAIGrounder:
    """Grounder for ``nowait.Scheduler``: re-locates a cached subgoal's target on the current image.

    The result is stored in ``subgoal.data[key]`` as (x, y) pixels. ``coords="norm1000"`` converts models that answer in
    0-1000 relative coordinates (e.g. Qwen3-VL) using the image size; ``"pixels"`` keeps the numbers as given.
    If the answer cannot be parsed, the cached data is kept and ``data["ground_failed"]`` is set.
    """

    def __init__(self, base_url: str, model: str, *, api_key: Optional[str] = None, image_key: Optional[str] = None,
                 coords: str = "pixels", key: str = "target", target: Callable[[Subgoal], str] = lambda s: s.text,
                 prompt: Callable[[str], str] = default_ground_prompt, max_tokens: int = 64, timeout: float = 60.0,
                 extra_body: Optional[dict] = None):
        if coords not in ("pixels", "norm1000"):
            raise ValueError("coords must be 'pixels' or 'norm1000'")
        self.base_url, self.model, self.api_key, self.image_key = base_url, model, api_key, image_key
        self.coords, self.key, self.target, self.prompt = coords, key, target, prompt
        self.kw = dict(max_tokens=max_tokens, temperature=0.0, timeout=timeout, extra_body=extra_body)

    def __call__(self, obs: Any, sg: Subgoal) -> Subgoal:
        ims = _images(obs, self.image_key)
        if not ims:
            raise ValueError("grounder needs an image")
        msgs = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": images.to_data_url(ims[0])}},
            {"type": "text", "text": self.prompt(self.target(sg))}]}]
        text = chat(self.base_url, self.model, msgs, self.api_key, **self.kw)
        xy = self.parse_point(text, images.size(ims[0]))
        data = dict(sg.data)
        if xy is None:
            data["ground_failed"] = True
        else:
            data[self.key] = xy
            data.pop("ground_failed", None)
        return Subgoal(sg.text, data, sg.index)

    def parse_point(self, text: str, wh: Optional[Sequence[int]]) -> Optional[tuple[float, float]]:
        nums = re.findall(r"-?\d+(?:\.\d+)?", text)
        if len(nums) < 2:
            return None
        x, y = float(nums[0]), float(nums[1])
        if self.coords == "norm1000":
            if wh is None:
                return None
            x, y = x / 1000.0 * wh[0], y / 1000.0 * wh[1]
        return x, y
