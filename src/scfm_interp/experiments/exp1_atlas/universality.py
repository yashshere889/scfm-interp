"""Cross-model universality (Experiment 1).

All seven models run on the same 50,000 held-out cells. Features are matched
across models by Pearson correlation of activations at the cell level (cell
profile = mean code over the cell's tokens), and at the gene level for
gene-token models ((cell, gene) units for shared-vocabulary genes). A match is
a mutual best partner with r >= threshold. A "concept" is a connected
component of the cross-model match graph; we count components spanning >= 4 of
the 7 models. A low match rate is informative (Geneformer -> multiDGD: 0.16).
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from ...sae.match import activation_correlation_match


def pairwise_matches(profiles: dict[str, np.ndarray], threshold: float = 0.5) -> pd.DataFrame:
    """``profiles[model]`` = (units x features), units aligned across models."""
    rows = []
    for a, b in itertools.combinations(sorted(profiles), 2):
        ab = activation_correlation_match(profiles[a], profiles[b], threshold)
        ba = activation_correlation_match(profiles[b], profiles[a], threshold)
        for fa in np.flatnonzero(ab["matched"]):
            fb = int(ab["partner"][fa])
            if ba["matched"][fb] and int(ba["partner"][fb]) == fa:
                rows.append((a, int(fa), b, fb, float(ab["r"][fa])))
    return pd.DataFrame(rows, columns=["model_a", "feat_a", "model_b", "feat_b", "r"])


def match_rates(profiles: dict[str, np.ndarray], matches: pd.DataFrame) -> pd.DataFrame:
    out = []
    for a, b in itertools.combinations(sorted(profiles), 2):
        m = matches[(matches.model_a == a) & (matches.model_b == b)]
        out.append({"a": a, "b": b, "n_matched": len(m),
                    "rate_a": len(m) / profiles[a].shape[1], "rate_b": len(m) / profiles[b].shape[1]})
    return pd.DataFrame(out)


def concepts(matches: pd.DataFrame, min_models: int = 4) -> list[set]:
    parent: dict = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in matches.itertuples(index=False):
        a, b = (r.model_a, r.feat_a), (r.model_b, r.feat_b)
        parent[find(a)] = find(b)
    comps: dict = {}
    for node in list(parent):
        comps.setdefault(find(node), set()).add(node)
    return [c for c in comps.values() if len({m for m, _ in c}) >= min_models]
