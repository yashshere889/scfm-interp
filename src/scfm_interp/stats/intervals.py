"""Confidence intervals used throughout the plan.

* Wilson score interval for hit rates (primary outcome: share of TFs that are
  target-specific hits). With n=100, p=0.06 this gives ~[0.028, 0.125], matching
  the plan's "about 3-12%".
* Percentile bootstrap over independent units (TFs, cells, seeds).
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy import stats


def wilson_interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float, float]:
    """Return (p_hat, lower, upper) for k successes out of n."""
    if n <= 0:
        return (float("nan"), 0.0, 1.0)
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (p, max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_ci(values: Sequence | np.ndarray, stat: Callable[[np.ndarray], float] = np.mean,
                 n_boot: int = 10_000, alpha: float = 0.05,
                 rng: np.random.Generator | None = None) -> tuple[float, float, float]:
    """Percentile bootstrap of ``stat`` over the first axis of ``values``."""
    rng = rng or np.random.default_rng(0)
    v = np.asarray(values)
    n = len(v)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.array([stat(v[i]) for i in idx])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return (float(stat(v)), float(lo), float(hi))


def bootstrap_diff(a: Sequence, b: Sequence, stat: Callable[[np.ndarray], float] = np.mean,
                   n_boot: int = 10_000, alpha: float = 0.05,
                   rng: np.random.Generator | None = None) -> dict:
    """Bootstrap ``stat(a) - stat(b)`` resampling a and b independently.

    Used for H3 (pooled protein-token models vs the rest, unit = TF x model) and
    for "model beats baseline" comparisons (paired version: pass the per-TF
    difference as ``a`` and an empty ``b``).
    """
    rng = rng or np.random.default_rng(0)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(b) == 0:
        est, lo, hi = bootstrap_ci(a, stat, n_boot, alpha, rng)
        boots = None
    else:
        ia = rng.integers(0, len(a), size=(n_boot, len(a)))
        ib = rng.integers(0, len(b), size=(n_boot, len(b)))
        boots = np.array([stat(a[i]) - stat(b[j]) for i, j in zip(ia, ib)])
        est = stat(a) - stat(b)
        lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"estimate": float(est), "lower": float(lo), "upper": float(hi),
            "excludes_zero": bool(lo > 0 or hi < 0)}
