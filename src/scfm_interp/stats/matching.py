"""Matched null gene sets.

Every gene comparison in the plan is matched on expression level, annotation
degree, gene length and GC content (Experiment 4 "matched nulls everywhere");
Experiment 2 additionally requires non-targets that are not differentially
expressed in the knockdown. Optionally, ``coexpr_with_tf`` can be added as a
covariate so that targets and non-targets are equally co-expressed with the TF
(see docs/METHODS_NOTES.md: this is the knob to turn if the Gate 1 copula
control shows the test is co-expression sensitive).

Algorithm: covariates are converted to quantile bins; candidates in the same
joint bin are sampled without replacement. If a stratum runs out, the nearest
candidates in standardised covariate space are used, and the shortfall is
reported so it can be audited.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def covariate_bins(cov: pd.DataFrame, n_bins: int | dict = 10) -> pd.DataFrame:
    out = {}
    for c in cov.columns:
        nb = n_bins[c] if isinstance(n_bins, dict) else n_bins
        x = cov[c].astype(float)
        try:
            out[c] = pd.qcut(x.rank(method="first"), q=nb, labels=False)
        except ValueError:
            out[c] = pd.Series(0, index=cov.index)
    return pd.DataFrame(out, index=cov.index)


def match_genes(targets, candidates, cov: pd.DataFrame, k: int = 1, n_bins: int | dict = 10,
                rng: np.random.Generator | None = None, weights: dict | None = None) -> dict:
    """Pick ``k`` matched candidates per target gene.

    Parameters
    ----------
    targets, candidates : iterables of gene ids present in ``cov.index``
    cov : covariates (numeric columns), rows indexed by gene id
    weights : optional per-covariate weights for the nearest-neighbour fallback
    Returns dict with ``matches`` (list of matched gene ids, len ~ k*len(targets)),
    ``pairs`` (target -> list), ``exact_fraction`` (share matched inside stratum).
    """
    rng = rng or np.random.default_rng(0)
    targets = [g for g in targets if g in cov.index]
    cand = [g for g in candidates if g in cov.index and g not in set(targets)]
    if not targets or not cand:
        return {"matches": [], "pairs": {}, "exact_fraction": float("nan"), "shortfall": len(targets) * k}
    universe = cov.loc[list(dict.fromkeys(targets + cand))]
    if n_bins:  # exact strata first, nearest-neighbour fallback
        key = covariate_bins(universe, n_bins).astype(str).agg("|".join, axis=1)
    else:       # pure (weighted) nearest-neighbour matching
        key = pd.Series([f"_{i}" for i in range(len(universe))], index=universe.index)
    z = (universe - universe.mean()) / universe.std(ddof=0).replace(0, 1)
    if weights:  # emphasise covariates in the nearest-neighbour fallback
        z = z * pd.Series({c: float(weights.get(c, 1.0)) for c in z.columns})
    pool = {}
    for g in cand:
        pool.setdefault(key[g], []).append(g)
    for v in pool.values():
        rng.shuffle(v)
    used: set = set()
    pairs, exact, shortfall = {}, 0, 0
    order = list(targets)
    rng.shuffle(order)
    zc = z.loc[cand].to_numpy()
    cand_arr = np.array(cand)
    for t in order:
        got = []
        stratum = pool.get(key[t], [])
        while stratum and len(got) < k:
            g = stratum.pop()
            if g not in used:
                got.append(g)
                used.add(g)
                exact += 1
        if len(got) < k:
            d = np.linalg.norm(zc - z.loc[t].to_numpy(), axis=1)
            for j in np.argsort(d):
                g = cand_arr[j]
                if g not in used:
                    got.append(g)
                    used.add(g)
                    if len(got) == k:
                        break
            shortfall += k - len(got)
        pairs[t] = got
    matches = [g for t in targets for g in pairs.get(t, [])]
    return {"matches": matches, "pairs": pairs,
            "exact_fraction": exact / max(1, len(targets) * k), "shortfall": shortfall}


def balance_table(targets, matches, cov: pd.DataFrame) -> pd.DataFrame:
    """Standardised mean differences per covariate (|SMD| < 0.1 is good balance)."""
    a = cov.loc[[g for g in targets if g in cov.index]]
    b = cov.loc[[g for g in matches if g in cov.index]]
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2).replace(0, np.nan)
    return pd.DataFrame({"target_mean": a.mean(), "matched_mean": b.mean(),
                         "smd": (a.mean() - b.mean()) / pooled})
