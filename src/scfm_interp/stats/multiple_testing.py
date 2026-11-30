from __future__ import annotations

import numpy as np


def benjamini_hochberg(pvals, q: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """BH step-up. Returns (reject mask, adjusted q-values); NaNs are never rejected."""
    p = np.asarray(pvals, dtype=float)
    out_q = np.full(p.shape, np.nan)
    reject = np.zeros(p.shape, dtype=bool)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m == 0:
        return reject, out_q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    qv = np.minimum.accumulate(ranked[::-1])[::-1]
    qv = np.clip(qv, 0, 1)
    tmp = np.empty(m)
    tmp[order] = qv
    out_q[ok] = tmp
    reject[ok] = tmp <= q
    return reject, out_q
