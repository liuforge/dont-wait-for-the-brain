"""Policy-side adapters: run a language-conditioned policy on the subgoal returned by ``Scheduler.step``.

Both adapters clear the policy's pending action chunk when the subgoal changes, so actions planned for the previous
subgoal are not executed after a switch (as in the paper's loop).
"""
from __future__ import annotations

from typing import Any, Optional

from ..scheduler import Subgoal


def _key(sg: Subgoal) -> tuple:
    return (sg.index, sg.text, repr(sorted(sg.data.items())))


class OpenPIPolicy:
    """openpi policy server (``openpi_client``); the subgoal text is sent as the prompt.

    ``__call__(obs, subgoal)`` returns the next action. The server answers with an action chunk; the adapter executes it
    step by step and asks again when it is used up or the subgoal changes. Needs the official client unless a client with
    ``infer(obs) -> {"actions": ...}`` is passed:
    ``pip install "openpi-client @ git+https://github.com/Physical-Intelligence/openpi#subdirectory=packages/openpi-client"``
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 8000, prompt_key: str = "prompt",
                 client: Any = None, chunk_steps: Optional[int] = None):
        if client is None:
            from openpi_client import websocket_client_policy   # optional dependency
            client = websocket_client_policy.WebsocketClientPolicy(host=host, port=port)
        self.client, self.prompt_key, self.chunk_steps = client, prompt_key, chunk_steps
        self._queue: list = []
        self._last: Optional[tuple] = None

    def reset(self) -> None:
        self._queue, self._last = [], None

    def __call__(self, obs: dict, subgoal: Subgoal) -> Any:
        if self._last != _key(subgoal):
            self._queue, self._last = [], _key(subgoal)
        if not self._queue:
            chunk = list(self.client.infer(dict(obs) | {self.prompt_key: subgoal.text})["actions"])
            self._queue = chunk[: self.chunk_steps] if self.chunk_steps else chunk
        return self._queue.pop(0)


class LeRobotPolicy:
    """LeRobot policy (e.g. SmolVLA, pi0): the subgoal text goes into the batch as ``task``.

    ``__call__(batch, subgoal)`` returns ``policy.select_action(batch)``; the policy's own action queue is reset when the
    subgoal changes.
    """

    def __init__(self, policy: Any, task_key: str = "task"):
        self.policy, self.task_key = policy, task_key
        self._last: Optional[tuple] = None

    def reset(self) -> None:
        self.policy.reset()
        self._last = None

    def __call__(self, batch: dict, subgoal: Subgoal) -> Any:
        if self._last != _key(subgoal):
            self.policy.reset()
            self._last = _key(subgoal)
        return self.policy.select_action(dict(batch) | {self.task_key: [subgoal.text]})
