"""Negative control: same gene-gene covariance, no directed structure.

A Gaussian copula fitted to (unperturbed) simulated cells: each gene's counts
are mapped to normal scores through its empirical CDF (random tie-breaking),
the correlation matrix of the scores is estimated, and new cells are drawn as
z ~ N(0, R) mapped back through each gene's empirical quantile function. Cells
therefore keep the marginals and the co-expression of the GRN data, but no
gene causes any other.

Knockdown in the copula world: perturbed cells are fresh copula draws whose
*regulator* counts are binomially thinned by the knockdown factor; nothing
downstream changes. The ground-truth target labels still come from the GRN, so
a test that responds to co-expression (targets are co-expressed with their
regulator) rather than regulation will produce hits here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

CONTROL = "non-targeting"


class GaussianCopula:
    def fit(self, counts: np.ndarray, rng=None, shrink: float = 0.05) -> "GaussianCopula":
        rng = rng or np.random.default_rng(0)
        n, g = counts.shape
        u = (stats.rankdata(counts + rng.random(counts.shape) * 1e-6, axis=0) - 0.5) / n
        z = stats.norm.ppf(u)
        R = np.corrcoef(z, rowvar=False)
        R = np.nan_to_num(R)
        np.fill_diagonal(R, 1.0)
        self.R = (1 - shrink) * R + shrink * np.eye(g)
        self.sorted = np.sort(counts, axis=0)
        self.L = np.linalg.cholesky(self.R + 1e-6 * np.eye(g))
        return self

    def sample(self, n: int, rng=None) -> np.ndarray:
        rng = rng or np.random.default_rng(0)
        z = rng.standard_normal((n, self.R.shape[0])) @ self.L.T
        u = stats.norm.cdf(z)
        idx = np.clip((u * len(self.sorted)).astype(int), 0, len(self.sorted) - 1)
        return np.take_along_axis(self.sorted, idx, axis=0).astype(np.float32)


def copula_perturb_screen(cop: GaussianCopula, regulators, kd_factor: dict, n_control: int, n_per_kd: int,
                          n_batches: int = 4, rng=None) -> dict:
    rng = rng or np.random.default_rng(0)
    parts, labels = [cop.sample(n_control, rng)], [CONTROL] * n_control
    for r in regulators:
        Xk = cop.sample(n_per_kd, rng)
        Xk[:, int(r)] = rng.binomial(Xk[:, int(r)].astype(int), kd_factor[int(r)]).astype(np.float32)
        parts.append(Xk)
        labels += [f"G{int(r)}"] * n_per_kd
    X = np.concatenate(parts)
    obs = pd.DataFrame({"gene": labels, "gem_group": rng.integers(0, n_batches, len(labels))})
    obs["UMI_count"] = X.sum(1)
    return {"X": X, "obs": obs}
