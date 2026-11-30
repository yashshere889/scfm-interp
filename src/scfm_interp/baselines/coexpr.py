"""Co-expression dictionary baseline (ICA or NMF).

Fitted on log-normalised expression of (a subsample of) the same activation
corpus cells, with the same number of components as the SAE it is compared to,
capped at the number of genes (ICA/NMF cannot be over-complete; the cap is
recorded).

Gene-level "feature activation" mirrors a gene-token SAE feature: for cell c,
gene g and component f, a[c, g, f] = x[c, g] * W[f, g] - gene g's contribution
to component f in cell c. A knockdown changes it only through the measured
expression of g itself, so this baseline is exactly what a pure co-expression /
own-expression readout scores on the target-specificity test.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import FastICA, MiniBatchNMF


class CoexpressionDictionary:
    def __init__(self, method: str = "nmf", n_components: int = 1024, seed: int = 0, max_iter: int = 400):
        self.method, self.requested, self.seed, self.max_iter = method, n_components, seed, max_iter
        self.W: np.ndarray | None = None  # (F, G)
        self.gene_idx: np.ndarray | None = None

    @staticmethod
    def lognorm(X):
        X = np.asarray(X, dtype=np.float64)
        s = X.sum(1, keepdims=True)
        s[s == 0] = 1
        return np.log1p(X / s * 1e4)

    def fit(self, X: np.ndarray, gene_idx: np.ndarray) -> "CoexpressionDictionary":
        L = self.lognorm(X)
        k = int(min(self.requested, L.shape[1], L.shape[0]))
        self.n_components = k
        self.capped = k < self.requested
        if self.method == "nmf":
            m = MiniBatchNMF(n_components=k, random_state=self.seed, max_iter=self.max_iter, init="nndsvda")
            m.fit(L)
            self.W = m.components_
        elif self.method == "ica":
            m = FastICA(n_components=k, random_state=self.seed, max_iter=self.max_iter, whiten="unit-variance")
            m.fit(L)
            self.W = m.components_
        else:
            raise ValueError(self.method)
        self.gene_idx = np.asarray(gene_idx)
        self._col = {int(g): j for j, g in enumerate(self.gene_idx)}
        return self

    @property
    def n_features(self) -> int:
        return self.W.shape[0]

    def gene_features(self, X, var_gene_idx, genes_of_interest) -> np.ndarray:
        """(cells, genes_of_interest, F); NaN where the gene is not expressed
        (no token in gene-token models)."""
        L = self.lognorm(X)
        col_of = {int(g): j for j, g in enumerate(var_gene_idx) if g >= 0}
        out = np.full((L.shape[0], len(genes_of_interest), self.n_features), np.nan, np.float32)
        for k, g in enumerate(genes_of_interest):
            j, w = col_of.get(int(g)), self._col.get(int(g))
            if j is None or w is None:
                continue
            x = L[:, j]
            vals = x[:, None] * self.W[:, w][None, :]
            vals[x == 0] = np.nan
            out[:, k] = vals
        return out
