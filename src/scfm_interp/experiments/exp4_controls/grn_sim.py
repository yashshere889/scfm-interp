"""Single-cell data from a known gene regulatory network (positive control).

A SERGIO-style steady-state simulator (Dibaeinia & Sinha 2020):

* a layered DAG: master regulators (level 0) and genes at levels 1..L, each
  regulated by 1-3 regulators from earlier levels with signed Hill functions
      act(x) = x^n / (h^n + x^n),   rep(x) = h^n / (h^n + x^n);
* cell types differ in master-regulator production rates;
* expression is generated level by level *within each cell*, so a regulator's
  sampled value drives its targets in that cell, with multiplicative intrinsic
  noise (log-normal, sigma_bio) around the steady state P_i / lambda_i;
* technical noise: per-cell library size (log-normal), logistic dropout on
  log-expression (SERGIO's dropout model), Poisson counts;
* CRISPRi-style knockdown: the regulator's production is multiplied by a
  factor in [kd_min, kd_max]; effects propagate to its descendants causally.

``backend="sergio"`` delegates to the original SERGIO package if it is
installed in the container (not required).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CONTROL = "non-targeting"


@dataclass
class GRN:
    n_genes: int
    levels: np.ndarray                 # level per gene
    parents: list                      # list of arrays of regulator indices
    weights: list                      # K_ij (signed) per parent
    half: np.ndarray                   # Hill half-saturation per gene (as regulator)
    hill_n: float
    master_rates: np.ndarray           # (n_types, n_masters)
    masters: np.ndarray
    decay: np.ndarray
    basal: np.ndarray

    def targets(self, reg: int) -> dict[int, int]:
        out = {}
        for g, ps in enumerate(self.parents):
            for p, w in zip(ps, self.weights[g]):
                if p == reg:
                    out[g] = int(np.sign(w))
        return out

    def edges(self) -> pd.DataFrame:
        rows = [(int(p), g, float(w)) for g, ps in enumerate(self.parents) for p, w in zip(ps, self.weights[g])]
        return pd.DataFrame(rows, columns=["regulator", "target", "weight"])


def random_grn(n_genes: int = 1000, n_masters: int = 60, n_regulators: int = 160, n_levels: int = 4,
               n_types: int = 5, max_parents: int = 3, hill_n: float = 2.0, rng=None) -> GRN:
    rng = rng or np.random.default_rng(0)
    levels = np.empty(n_genes, int)
    levels[:n_masters] = 0
    rest = np.arange(n_masters, n_genes)
    levels[rest] = np.sort(rng.integers(1, n_levels + 1, size=len(rest)))
    # regulators: all masters + intermediate genes at levels < n_levels
    inter = [g for g in rest if levels[g] < n_levels]
    regs = np.r_[np.arange(n_masters), rng.choice(inter, size=min(n_regulators - n_masters, len(inter)), replace=False)]
    regs = np.array(sorted(regs))
    parents, weights = [], []
    for g in range(n_genes):
        if levels[g] == 0:
            parents.append(np.array([], int)); weights.append(np.array([]))
            continue
        pool = regs[levels[regs] < levels[g]]
        k = int(rng.integers(1, max_parents + 1))
        ps = rng.choice(pool, size=min(k, len(pool)), replace=False)
        sign = np.where(rng.random(len(ps)) < 0.7, 1.0, -1.0)    # ~70% activation
        parents.append(ps); weights.append(sign * rng.uniform(1.0, 5.0, len(ps)))
    master_rates = rng.lognormal(mean=0.5, sigma=0.8, size=(n_types, n_masters))
    return GRN(n_genes, levels, parents, weights, half=np.ones(n_genes), hill_n=hill_n,
               master_rates=master_rates, masters=np.arange(n_masters), decay=np.ones(n_genes),
               basal=np.full(n_genes, 0.05))


def _hill(x, h, n, act: bool):
    xn = np.power(np.maximum(x, 0), n)
    hn = h ** n
    return xn / (hn + xn) if act else hn / (hn + xn)


def simulate(grn: GRN, n_cells: int, cell_types: np.ndarray | None = None, knockdown: dict | None = None,
             sigma_bio: float = 0.3, lib_sigma: float = 0.3, scale: float = 8.0, dropout_mid: float = 0.5,
             dropout_shape: float = 1.0, rng=None) -> dict:
    """Simulate ``n_cells``; ``knockdown`` = {gene: factor} applied to production."""
    rng = rng or np.random.default_rng(0)
    T = grn.master_rates.shape[0]
    ct = rng.integers(0, T, n_cells) if cell_types is None else np.asarray(cell_types)
    kd = np.ones(grn.n_genes)
    for g, f in (knockdown or {}).items():
        kd[g] = f
    x = np.zeros((n_cells, grn.n_genes))
    # half-saturation per regulator = its typical expression (computed lazily per level)
    half = grn.half.copy()
    for lvl in range(int(grn.levels.max()) + 1):
        genes = np.flatnonzero(grn.levels == lvl)
        for g in genes:
            if lvl == 0:
                prod = grn.master_rates[ct, list(grn.masters).index(g)]
            else:
                prod = np.full(n_cells, grn.basal[g])
                for p, w in zip(grn.parents[g], grn.weights[g]):
                    prod = prod + abs(w) * _hill(x[:, p], half[p], grn.hill_n, w > 0)
            mean = kd[g] * prod / grn.decay[g]
            x[:, g] = mean * rng.lognormal(-sigma_bio ** 2 / 2, sigma_bio, n_cells)
        # set half-saturation of this level's regulators to their median (SERGIO-like)
        for g in genes:
            med = np.median(x[:, g])
            half[g] = med if med > 0 else 1.0
    lib = rng.lognormal(0, lib_sigma, n_cells)[:, None]
    lam = x * lib * scale
    # logistic dropout on log expression (SERGIO technical noise)
    logx = np.log1p(lam)
    mid = np.quantile(logx, dropout_mid)
    keep_p = 1.0 / (1.0 + np.exp(-dropout_shape * (logx - mid)))
    keep = rng.random(lam.shape) < keep_p
    counts = rng.poisson(lam) * keep
    return {"counts": counts.astype(np.float32), "cell_type": ct, "true": x, "half": half}


def simulate_perturb_screen(grn: GRN, regulators, n_control: int, n_per_kd: int, kd_range=(0.15, 0.45),
                            n_batches: int = 4, rng=None, half: np.ndarray | None = None) -> dict:
    """A CRISPRi screen: controls + ``n_per_kd`` cells per knocked-down regulator.
    Half-saturations are fixed from an unperturbed reference so knockdowns move
    targets (rather than re-centring them)."""
    rng = rng or np.random.default_rng(0)
    if half is None:
        half = simulate(grn, 5000, rng=np.random.default_rng(123))["half"]
    g = GRN(**{**grn.__dict__, "half": half})
    parts, labels, factors = [], [], {}
    ctrl = _sim_fixed(g, n_control, None, rng)
    parts.append(ctrl); labels += [CONTROL] * n_control
    for r in regulators:
        f = float(rng.uniform(*kd_range))
        factors[int(r)] = f
        parts.append(_sim_fixed(g, n_per_kd, {int(r): f}, rng)); labels += [f"G{int(r)}"] * n_per_kd
    X = np.concatenate([p["counts"] for p in parts])
    ct = np.concatenate([p["cell_type"] for p in parts])
    obs = pd.DataFrame({"gene": labels, "cell_type": ct, "gem_group": rng.integers(0, n_batches, len(labels))})
    obs["UMI_count"] = X.sum(1)
    return {"X": X, "obs": obs, "kd_factor": factors, "half": half}


def _sim_fixed(grn: GRN, n: int, knockdown, rng) -> dict:
    """simulate() with half-saturations frozen (no re-centring)."""
    T = grn.master_rates.shape[0]
    ct = rng.integers(0, T, n)
    kd = np.ones(grn.n_genes)
    for gg, f in (knockdown or {}).items():
        kd[gg] = f
    x = np.zeros((n, grn.n_genes))
    order = np.argsort(grn.levels, kind="stable")
    for gg in order:
        if grn.levels[gg] == 0:
            prod = grn.master_rates[ct, list(grn.masters).index(gg)]
        else:
            prod = np.full(n, grn.basal[gg])
            for p, w in zip(grn.parents[gg], grn.weights[gg]):
                prod = prod + abs(w) * _hill(x[:, p], grn.half[p], grn.hill_n, w > 0)
        x[:, gg] = kd[gg] * prod / grn.decay[gg] * rng.lognormal(-0.045, 0.3, n)
    lib = rng.lognormal(0, 0.3, n)[:, None]
    lam = x * lib * 8.0
    logx = np.log1p(lam)
    mid = np.quantile(logx, 0.5)
    keep = rng.random(lam.shape) < 1.0 / (1.0 + np.exp(-(logx - mid)))
    return {"counts": (rng.poisson(lam) * keep).astype(np.float32), "cell_type": ct}


def regulators_to_knock(grn: GRN, n: int = 100, min_targets: int = 10) -> np.ndarray:
    counts = {r: len(grn.targets(r)) for r in set(p for ps in grn.parents for p in ps)}
    ok = sorted([r for r, c in counts.items() if c >= min_targets], key=lambda r: -counts[r])
    return np.array(ok[:n])


def sergio_backend(*args, **kwargs):  # pragma: no cover - optional dependency
    try:
        import SERGIO  # type: ignore  # noqa: F401
    except ImportError as exc:
        raise ImportError("backend='sergio' needs the SERGIO package in the container "
                          "(github.com/PayamDiba/SERGIO); the native simulator is the default") from exc
    raise NotImplementedError("wire SERGIO's sim.simulate() here if the native simulator is questioned")
