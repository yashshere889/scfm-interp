"""Representational similarity analysis (3d UCE, 3e scBERT).

Gene representation at a layer = mean token state of that gene over the
activation cache. RSA = Spearman correlation between the upper triangles of the
model's gene-gene cosine-similarity matrix and a reference similarity
(ESM2 protein embeddings, corpus co-expression, gene2vec), on a common gene
subset, with a gene-bootstrap interval.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def gene_means(acts: np.ndarray, gene_ids: np.ndarray, min_tokens: int = 20) -> tuple[np.ndarray, np.ndarray]:
    g, inv, cnt = np.unique(gene_ids, return_inverse=True, return_counts=True)
    s = np.zeros((len(g), acts.shape[1]))
    np.add.at(s, inv, acts.astype(np.float64))
    keep = (cnt >= min_tokens) & (g >= 0)
    return g[keep], (s / cnt[:, None])[keep]


def cosine_matrix(X: np.ndarray) -> np.ndarray:
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True).clip(1e-12)
    return Xn @ Xn.T


def rsa(model_rep: np.ndarray, ref_sim: np.ndarray, n_boot: int = 200, rng=None) -> dict:
    rng = rng or np.random.default_rng(0)
    S = cosine_matrix(model_rep)
    iu = np.triu_indices(len(S), 1)
    r = stats.spearmanr(S[iu], ref_sim[iu]).statistic
    boots = []
    n = len(S)
    for _ in range(n_boot):
        idx = np.unique(rng.choice(n, n, replace=True))
        if len(idx) < 10:
            continue
        sub = np.ix_(idx, idx)
        ju = np.triu_indices(len(idx), 1)
        boots.append(stats.spearmanr(S[sub][ju], ref_sim[sub][ju]).statistic)
    lo, hi = np.quantile(boots, [0.025, 0.975]) if boots else (np.nan, np.nan)
    return {"rsa": float(r), "lower": float(lo), "upper": float(hi), "n_genes": int(n)}


def coexpression_similarity(Xlog: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.corrcoef(Xlog, rowvar=False))


def layer_curve(per_layer_reps: dict[int, np.ndarray], refs: dict[str, np.ndarray], rng=None) -> dict:
    return {name: {l: rsa(rep, ref, rng=rng) for l, rep in sorted(per_layer_reps.items())}
            for name, ref in refs.items()}


def trend(curve: dict[int, dict]) -> float:
    """Spearman of RSA vs depth (sign tells whether similarity rises with depth)."""
    ls = sorted(curve)
    return float(stats.spearmanr(ls, [curve[l]["rsa"] for l in ls]).statistic) if len(ls) > 2 else float("nan")
