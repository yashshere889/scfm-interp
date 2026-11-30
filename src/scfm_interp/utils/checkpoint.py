"""Pre-emption-safe checkpointing for Slurm jobs on Barkla.

Low-priority GPU partitions (gpu-a100-lowbig, gpu-a-lowsmall, gpu-l40s-low)
pre-empt and *requeue* jobs (GPU guide §14.2), and every partition has a wall
clock. Long loops therefore:

* write checkpoints atomically (tmp file + rename) so a kill mid-write never
  corrupts the last good state;
* checkpoint on a timer (``checkpoint_every_minutes``) and when Slurm sends
  SIGTERM / SIGUSR1 (request with ``#SBATCH --signal=B:USR1@300``);
* resume transparently from the latest checkpoint when restarted.
"""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path
from typing import Any, Callable

import torch


def atomic_torch_save(obj: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_write_json(obj: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)
    os.replace(tmp, path)


def _json_default(o: Any):
    import numpy as np

    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


class Checkpointer:
    """Timer + signal driven checkpointing.

    Usage::

        ck = Checkpointer(path, every_minutes=20)
        state = ck.load() or init_state()
        for step in ...:
            ...
            if ck.due():
                ck.save(state)
        ck.save(state, final=True)
    """

    def __init__(self, path: Path, every_minutes: float = 20.0, install_signals: bool = True):
        self.path = Path(path)
        self.every = every_minutes * 60.0
        self._last = time.monotonic()
        self.stop_requested = False
        if install_signals:
            for sig in (signal.SIGTERM, signal.SIGUSR1):
                try:
                    signal.signal(sig, self._on_signal)
                except (ValueError, OSError):  # not main thread / unsupported
                    pass

    def _on_signal(self, signum, frame):  # pragma: no cover - signal path
        self.stop_requested = True

    def due(self) -> bool:
        return self.stop_requested or (time.monotonic() - self._last) >= self.every

    def save(self, state: dict, final: bool = False) -> None:
        state = dict(state)
        state["_final"] = final
        state["_saved_at"] = time.time()
        atomic_torch_save(state, self.path)
        self._last = time.monotonic()

    def load(self, map_location: str | None = "cpu") -> dict | None:
        if not self.path.exists():
            return None
        return torch.load(self.path, map_location=map_location, weights_only=False)

    def is_final(self) -> bool:
        st = self.load()
        return bool(st and st.get("_final"))


def run_if_not_done(marker: Path, fn: Callable[[], Any]) -> Any:
    """Idempotent stage wrapper: skip if ``marker`` exists, else run and touch it."""
    marker = Path(marker)
    if marker.exists():
        return None
    out = fn()
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
    return out
