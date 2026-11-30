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


def label_permutation_test_torch(E, is_target, n_perm: int = 10_000, seed: int = 0,
                                 device: str | None = None, chunk: int = 500) -> dict:
    """Same test as :func:`label_permutation_test` (alternative='greater') on GPU.

    Used for the real Experiment 2 runs (~900 genes x ~20k features x 10k perms).
    """
    import torch

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    E = torch.as_tensor(np.asarray(E, dtype=np.float32), device=dev)
    if E.ndim == 1:
        E = E[:, None]
    lab = torch.as_tensor(np.asarray(is_target, dtype=bool), device=dev)
    n, f = E.shape
    nt = int(lab.sum())
    if nt == 0 or nt == n:
        raise ValueError("need both target and non-target genes")
    total = E.sum(0)
    obs = E[lab].sum(0) / nt - (total - E[lab].sum(0)) / (n - nt)
    g = torch.Generator(device=dev).manual_seed(seed)
    ge = torch.zeros(f, device=dev)
    done = 0
    while done < n_perm:
        b = min(chunk, n_perm - done)
        idx = torch.argsort(torch.rand((b, n), generator=g, device=dev), dim=1)[:, :nt]
        M = torch.zeros((b, n), device=dev).scatter_(1, idx, 1.0)
        s = M @ E
        null = s / nt - (total - s) / (n - nt)
        ge += (null >= obs - 1e-6).sum(0)
        done += b
    p = ((1 + ge) / (1 + n_perm)).cpu().numpy().astype(np.float64)
    return {"statistic": obs.cpu().numpy(), "pvalue": p, "n_perm": n_perm}


def adaptive_permutation_test_torch(E, is_target, n_perm: int = 10_000, n_perm_max: int = 1_000_000,
                                    refine_below: float | None = None, n_tests: int | None = None,
                                    q: float = 0.05, seed: int = 0, device: str | None = None,
                                    chunk: int = 500) -> dict:
    """Permutation p-values with enough resolution for BH across many features.

    With m features, BH can only reject at p <= q/m; a fixed 10,000-shuffle test
    has a floor of 1/10,001, so for m ~ 20,000 SAE features *no* feature can
    ever pass. Stage 1 runs ``n_perm`` shuffles for all features; features whose
    p-value is below ``refine_below`` (default: 10 x the stage-1 floor) are
    re-tested with additional shuffles in rounds (x10) until each has >= 20
    exceedances (p estimated to ~20% relative error) or ``n_perm_max`` shuffles
    are reached. Each round uses fresh permutations; counts are pooled, so the
    p-values remain valid permutation p-values (1 + exceed) / (1 + total).
    """
    res = label_permutation_test_torch(E, is_target, n_perm=n_perm, seed=seed, device=device, chunk=chunk)
    E = np.asarray(E, dtype=np.float32)
    if E.ndim == 1:
        E = E[:, None]
    p = res["pvalue"].copy()
    exceed = np.round(p * (1 + n_perm) - 1)
    total = np.full(len(p), n_perm, dtype=np.int64)
    m = n_tests or len(p)
    thr = refine_below if refine_below is not None else max(10.0 / (1 + n_perm), q / m * 10)
    rnd, cur = 1, n_perm
    while True:
        todo = np.flatnonzero((p <= thr) & (exceed < 20) & (total < n_perm_max))
        if len(todo) == 0:
            break
        add = int(min(cur * 9, n_perm_max - total[todo].min()))
        if add <= 0:
            break
        r2 = label_permutation_test_torch(E[:, todo], is_target, n_perm=add, seed=seed + 1000 * rnd,
                                          device=device, chunk=chunk)
        ex2 = np.round(r2["pvalue"] * (1 + add) - 1)
        exceed[todo] += ex2
        total[todo] += add
        p[todo] = (1 + exceed[todo]) / (1 + total[todo])
        cur += add
        rnd += 1
    return {"statistic": res["statistic"], "pvalue": p, "n_perm": total}
