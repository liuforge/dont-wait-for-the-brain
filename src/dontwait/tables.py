"""Calibration tables used by the scheduler.

All times are in seconds. The tables released with the paper store subtask durations in control steps at 20 Hz;
load them with ``Tables.from_dir(path, hz=20)``. Tables written by ``dontwait calibrate`` carry
``"_meta": {"unit": "s"}`` and need no conversion.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


def _load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def _strip_meta(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


@dataclass
class Tables:
    """Per-task tables.

    durations[task][k] = (q10, q50, q90) of the duration of subtask k (seconds), from zero-latency rollouts.
    acc[task]["k{b}:{j}"] = accuracy of the j-th lookahead subgoal requested during subtask stage b (0, 1, >=2);
        plain "{j}" keys (accuracy by depth only) are also accepted.
    acc_now[task]["k{b}"] = accuracy of asking at a subtask of stage b itself; a "*" task applies to all tasks.
    n_subtasks[task] = median number of subtasks per episode.
    """

    durations: dict[str, dict[int, tuple[float, float, float]]] = field(default_factory=dict)
    acc: dict[str, dict[str, float]] = field(default_factory=dict)
    acc_now: dict[str, dict[str, float]] = field(default_factory=dict)
    n_subtasks: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_files(cls, durations: str | Path, acc: str | Path | None = None, acc_now: str | Path | None = None,
                   n_subtasks: str | Path | None = None, hz: float | None = None) -> "Tables":
        raw = json.loads(Path(durations).read_text())
        unit_s = raw.get("_meta", {}).get("unit") == "s"
        if not unit_s and hz is None:
            raise ValueError("duration table has no '_meta': {'unit': 's'}; pass hz= to convert from control steps")
        scale = 1.0 if unit_s else 1.0 / hz
        dur = {task: {int(k): tuple(float(x) * scale for x in q) for k, q in ks.items()}
               for task, ks in _strip_meta(raw).items()}
        return cls(
            durations=dur,
            acc=_strip_meta(_load(Path(acc))) if acc else {},
            acc_now=_strip_meta(_load(Path(acc_now))) if acc_now else {},
            n_subtasks={t: float(n) for t, n in _strip_meta(_load(Path(n_subtasks))).items()} if n_subtasks else {},
        )

    @classmethod
    def from_dir(cls, path: str | Path, hz: float | None = None, durations: str = "durations.json",
                 acc: str | None = "acc.json", acc_now: str | None = "acc_now.json",
                 n_subtasks: str | None = "n_subtasks.json") -> "Tables":
        p = Path(path)
        opt = lambda name: p / name if name and (p / name).exists() else None  # noqa: E731
        return cls.from_files(p / durations, opt(acc), opt(acc_now), opt(n_subtasks), hz=hz)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        dur = {"_meta": {"unit": "s"}} | {t: {str(k): list(q) for k, q in ks.items()} for t, ks in self.durations.items()}
        (p / "durations.json").write_text(json.dumps(dur, indent=1))
        for name, d in [("acc.json", self.acc), ("acc_now.json", self.acc_now), ("n_subtasks.json", self.n_subtasks)]:
            if d:
                (p / name).write_text(json.dumps(d, indent=1))

    # --- lookups (same conventions as the paper's code) ---

    def duration(self, task: str, k: int) -> tuple[float, float, float] | None:
        return self.durations.get(task, {}).get(int(k))

    def lookahead_acc(self, task: str, k: int, j: int) -> float:
        """Accuracy of the j-th subgoal requested during subtask k; 0 if unknown (no prefetch that deep)."""
        a = self.acc.get(task, {})
        if any(key.startswith("k") for key in a):
            return float(a.get(f"k{min(int(k), 2)}:{j}", 0.0))
        return float(a.get(str(j), 0.0))

    def now_acc(self, task: str, k: int) -> float:
        """Accuracy of asking at subtask k itself; 1 if unknown."""
        tab = self.acc_now.get(task) or self.acc_now.get("*") or {}
        v = tab.get(f"k{min(int(k), 2)}")
        if v is None:
            v = sum(tab.values()) / len(tab) if tab else 1.0
        return float(v)
