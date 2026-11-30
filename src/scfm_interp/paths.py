"""Barkla storage tiers, path resolution and storage budget checks.

Paths in ``configs/project.yaml`` are written either as absolute paths or as
``<tier>:<relative>`` where ``tier`` is one of ``scratch``, ``fastscratch``,
``data``, ``localscratch``. Resolution happens here so every script agrees on
where things live.

The budget check exists because the plan's activation caches (2-5 TB as
originally estimated) exceed the per-user quotas on Barkla (scratch 2 TB,
fastscratch 500 GB). Writers call :func:`check_budget` with the size they are
about to write and fail early instead of hitting a quota mid-job.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

TIERS = ("scratch", "fastscratch", "data", "localscratch")


class StorageBudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class Paths:
    cfg: Mapping

    def tier(self, name: str) -> Path:
        if name not in TIERS:
            raise KeyError(f"unknown storage tier {name!r}")
        return Path(self.cfg["paths"][name])

    def resolve(self, spec: str) -> Path:
        """Resolve ``tier:rel`` / absolute / named entry of ``paths``."""
        entries = self.cfg["paths"]
        if spec in TIERS:
            return self.tier(spec)
        if spec in entries:
            spec = entries[spec]
        if ":" in spec and not spec.startswith("/"):
            head, rel = spec.split(":", 1)
            if head in TIERS:
                return self.tier(head) / rel
            if head in entries:  # named entry as prefix, e.g. raw_data:ground_truth/x.tsv
                return self.resolve(entries[head]) / rel
            raise KeyError(f"unknown path prefix {head!r} in {spec!r}")
        return Path(spec)

    def __getattr__(self, item: str) -> Path:  # paths.sae, paths.results, ...
        if item.startswith("_") or item == "cfg":
            raise AttributeError(item)
        try:
            return self.resolve(item)
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(item) from exc

    # Convenience builders -------------------------------------------------
    def activation_dir(self, model: str, layer: int | str) -> Path:
        return self.activation_cache / model / f"layer_{layer}"

    def sae_dir(self, model: str, layer: int | str, run: str | None = None) -> Path:
        base = self.sae / model / f"layer_{layer}"
        return base / run if run else base

    def results_dir(self, experiment: str, *parts: str) -> Path:
        return self.results.joinpath(experiment, *parts)

    def is_writable_tier(self, path: Path) -> bool:
        """Compute nodes can write only to scratch, fastscratch and localscratch."""
        path = Path(path).resolve()
        data_root = self.tier("data").resolve()
        return not str(path).startswith(str(data_root))


def get_paths(cfg: Mapping) -> Paths:
    return Paths(cfg)


def dir_size_bytes(path: Path) -> int:
    total = 0
    if not Path(path).exists():
        return 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def tier_of(paths: Paths, path: Path) -> str | None:
    path = Path(path).absolute()
    best = None
    for t in TIERS:
        root = paths.tier(t).absolute()
        if str(path).startswith(str(root)):
            if best is None or len(str(root)) > len(str(paths.tier(best).absolute())):
                best = t
    return best


def check_budget(paths: Paths, target: Path, incoming_bytes: int) -> None:
    """Raise if writing ``incoming_bytes`` under ``target`` would exceed budget.

    The budget is the project's own cap per tier (``storage_budget_gb``), which
    is below the Barkla quota; we also respect actual free space on the device.
    """
    tier = tier_of(paths, target)
    budgets = paths.cfg.get("storage_budget_gb", {})
    if tier in budgets:
        used = dir_size_bytes(paths.tier(tier))
        cap = float(budgets[tier]) * 1024**3
        if used + incoming_bytes > cap:
            raise StorageBudgetExceeded(
                f"writing {incoming_bytes / 1e9:.1f} GB to {target} would put tier "
                f"{tier!r} at {(used + incoming_bytes) / 1e9:.1f} GB > budget "
                f"{cap / 1e9:.1f} GB. Free space, lower the cache size, or raise "
                f"storage_budget_gb.{tier} (Barkla quota: scratch 2TB, fastscratch 500GB)."
            )
    probe = Path(target)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if incoming_bytes > free:
        raise StorageBudgetExceeded(
            f"{incoming_bytes / 1e9:.1f} GB needed under {target}, only {free / 1e9:.1f} GB free"
        )


def estimate_cache_bytes(n_tokens: int, d_model: int, dtype_bytes: int = 2) -> int:
    return int(n_tokens) * int(d_model) * dtype_bytes
