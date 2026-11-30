"""Feature annotation enrichment.

Two tests per (feature, gene set):

1. hypergeometric over-representation of the feature's top genes, and
2. an empirical p-value against *matched* random top-gene lists, where each top
   gene is replaced by a gene with the same expression bin and annotation-degree
   bin. GO is biased towards well-studied genes; without (2) highly annotated,
   highly expressed genes produce spurious enrichments.

A feature is called enriched only if both survive BH at 5% FDR (applied by the
caller across all tests in a layer).
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats


def hypergeom_enrichment(top_genes: Sequence[str], gene_sets: Mapping[str, set],
                         universe: Sequence[str], min_size: int = 5, max_size: int = 500) -> pd.DataFrame:
    U = set(universe)
    top = set(top_genes) & U
    N, n = len(U), len(top)
    rows = []
    for name, gs in gene_sets.items():
        g = set(gs) & U
        K = len(g)
        if K < min_size or K > max_size or n == 0:
            continue
        k = len(top & g)
        p = stats.hypergeom.sf(k - 1, N, K, n) if k > 0 else 1.0
        rows.append((name, k, K, n, N, (k / n) / (K / N) if K else np.nan, p))
    return pd.DataFrame(rows, columns=["set", "overlap", "set_size", "n_top", "universe",
                                       "fold", "p_hypergeom"])


def matched_null_enrichment(top_genes: Sequence[str], gene_sets: Mapping[str, set],
                            strata: pd.Series, n_null: int = 1000,
                            rng: np.random.Generator | None = None,
                            sets_to_test: Sequence[str] | None = None) -> pd.DataFrame:
    """Empirical p of observed overlap vs stratum-matched random top lists.

    ``strata`` maps gene -> stratum label (e.g. "exprbin|degreebin"). Null lists
    draw, for every top gene, a random gene from the same stratum.
    """
    rng = rng or np.random.default_rng(0)
    top = [g for g in top_genes if g in strata.index]
    by_stratum: dict = {}
    for g, s in strata.items():
        by_stratum.setdefault(s, []).append(g)
    by_stratum = {s: np.array(v) for s, v in by_stratum.items()}
    names = list(sets_to_test) if sets_to_test is not None else list(gene_sets)
    universe = list(strata.index)
    gidx = {g: i for i, g in enumerate(universe)}
    membership = np.zeros((len(names), len(universe)), dtype=bool)
    for r, nm in enumerate(names):
        for g in gene_sets[nm]:
            j = gidx.get(g)
            if j is not None:
                membership[r, j] = True
    obs_idx = np.array([gidx[g] for g in top])
    obs = membership[:, obs_idx].sum(1) if len(obs_idx) else np.zeros(len(names))
    null_counts = np.zeros(len(names))
    top_strata = [strata[g] for g in top]
    for _ in range(n_null):
        draw = np.array([gidx[rng.choice(by_stratum[s])] for s in top_strata])
        null_counts += membership[:, draw].sum(1) >= obs
    p = (1 + null_counts) / (1 + n_null)
    return pd.DataFrame({"set": names, "overlap": obs, "p_matched": p})
