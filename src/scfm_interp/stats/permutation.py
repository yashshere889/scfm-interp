"""Vectorised label-permutation tests.

The Experiment 2 test asks, per SAE feature, whether its response is larger at
the TF's target genes than at matched non-target genes. Given an effect matrix
``E`` (genes x features) and a boolean ``is_target`` over genes, the statistic
per feature is ``mean(E[target]) - mean(E[non-target])``. Labels are shuffled
``n_perm`` times (default 10,000 per the plan) jointly across features, so the
feature-wise p-values share permutations and BH across features is valid under
PRDS.
"""

from __future__ import annotations

import numpy as np


def label_permutation_test(E: np.ndarray, is_target: np.ndarray, n_perm: int = 10_000,
                           rng: np.random.Generator | None = None,
                           alternative: str = "greater", chunk: int = 500) -> dict:
    rng = rng or np.random.default_rng(0)
    E = np.asarray(E, dtype=np.float64)
    if E.ndim == 1:
        E = E[:, None]
    lab = np.asarray(is_target, dtype=bool)
    n, f = E.shape
    nt = int(lab.sum())
    if nt == 0 or nt == n:
        raise ValueError("need both target and non-target genes")
    total = E.sum(0)

    def stat_from_sum(s_t):
        return s_t / nt - (total - s_t) / (n - nt)

    obs = stat_from_sum(E[lab].sum(0))
    ge = np.zeros(f)
    le = np.zeros(f)
    done = 0
    while done < n_perm:
        b = min(chunk, n_perm - done)
        # each row: a random subset of size nt as "targets"
        perm_idx = np.argsort(rng.random((b, n)), axis=1)[:, :nt]
        M = np.zeros((b, n))
        np.put_along_axis(M, perm_idx, 1.0, axis=1)
        s = M @ E  # (b, f)
        null = stat_from_sum(s)
        ge += (null >= obs - 1e-12).sum(0)
        le += (null <= obs + 1e-12).sum(0)
        done += b
    if alternative == "greater":
        p = (1 + ge) / (1 + n_perm)
    elif alternative == "less":
        p = (1 + le) / (1 + n_perm)
    else:
        p = np.minimum(1.0, 2 * np.minimum((1 + ge) / (1 + n_perm), (1 + le) / (1 + n_perm)))
    return {"statistic": obs, "pvalue": p, "n_perm": n_perm}
