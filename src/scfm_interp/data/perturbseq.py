"""Replogle et al. 2022 CRISPRi Perturb-seq (K562 genome-wide; RPE1 essential).

obs columns used (as in the released h5ad files): ``gene`` (target or
``non-targeting``), ``gem_group`` (10x lane = batch), ``UMI_count``.

Functions here implement the plan's Experiment 2 data steps:
* knockdown efficiency (target expression in perturbed vs same-batch controls);
* TF selection: in all model vocabularies, knockdown <= 50% of control, >= 50
  perturbed cells, >= 10 known targets in TRRUST or DoRothEA A-B;
* matched control cells: same gem groups, same number of cells, same
  sequencing-depth distribution (quantile matching on UMI counts);
* pseudobulk differential expression (Welch t on log-normalised expression),
  used to exclude DE genes from the non-target null and to sign targets for the
  direction metric.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from ..stats import benjamini_hochberg

CONTROL = "non-targeting"


def lognorm(X: np.ndarray, target: float = 1e4) -> np.ndarray:
    s = X.sum(1, keepdims=True)
    s[s == 0] = 1
    return np.log1p(X / s * target)


def _dense(X):
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


@dataclass
class PerturbData:
    """Thin view over a Perturb-seq AnnData (can be backed)."""

    adata: object
    target_col: str = "gene"
    batch_col: str = "gem_group"
    depth_col: str = "UMI_count"

    @property
    def obs(self) -> pd.DataFrame:
        return self.adata.obs

    def cells_for(self, gene: str) -> np.ndarray:
        return np.flatnonzero(self.obs[self.target_col].to_numpy() == gene)

    def control_cells(self) -> np.ndarray:
        return self.cells_for(CONTROL)

    def depth(self, rows: np.ndarray) -> np.ndarray:
        if self.depth_col in self.obs:
            return self.obs[self.depth_col].to_numpy()[rows]
        return np.asarray(_dense(self.adata.X[np.sort(rows)]).sum(1)).ravel()

    def X(self, rows: np.ndarray) -> np.ndarray:
        order = np.argsort(rows)
        Xs = _dense(self.adata.X[rows[order]])
        out = np.empty_like(Xs)
        out[order] = Xs
        return out

    def var_col(self, gene: str) -> int:
        names = self.adata.var["gene_name"] if "gene_name" in self.adata.var else self.adata.var_names
        hit = np.flatnonzero(np.asarray(names) == gene)
        return int(hit[0]) if len(hit) else -1


def matched_controls(pd_: PerturbData, pert_rows: np.ndarray, rng: np.random.Generator,
                     n: int | None = None) -> np.ndarray:
    """Same-batch controls with the perturbed cells' depth distribution."""
    ctrl = pd_.control_cells()
    b = pd_.obs[pd_.batch_col].to_numpy() if pd_.batch_col in pd_.obs else np.zeros(len(pd_.obs))
    pert_b = b[pert_rows]
    dep_p = pd_.depth(pert_rows)
    dep_c_all = pd_.depth(ctrl)
    chosen = []
    used = set()
    for batch_id in np.unique(pert_b):
        sel_p = pert_rows[pert_b == batch_id]
        pool = ctrl[b[ctrl] == batch_id]
        if len(pool) == 0:  # fall back to any control
            pool = ctrl
        dep_pool = dep_c_all[np.searchsorted(ctrl, pool)]
        order = np.argsort(dep_pool)
        pool, dep_pool = pool[order], dep_pool[order]
        for d in np.sort(pd_.depth(sel_p)):
            j = int(np.clip(np.searchsorted(dep_pool, d), 0, len(pool) - 1))
            # nearest unused neighbour
            for off in range(len(pool)):
                for k in (j - off, j + off):
                    if 0 <= k < len(pool) and pool[k] not in used:
                        used.add(pool[k])
                        chosen.append(pool[k])
                        break
                else:
                    continue
                break
    out = np.array(chosen, dtype=int)
    if n is not None and len(out) > n:
        out = rng.choice(out, n, replace=False)
    return out


def knockdown_ratio(pd_: PerturbData, gene: str, rng: np.random.Generator, max_cells: int = 500) -> float:
    rows = pd_.cells_for(gene)
    col = pd_.var_col(gene)
    if len(rows) == 0 or col < 0:
        return float("nan")
    rows = rng.choice(rows, min(max_cells, len(rows)), replace=False)
    ctrl = matched_controls(pd_, rows, rng)
    xp = lognorm(pd_.X(rows).astype(float))[:, col].mean()
    xc = lognorm(pd_.X(ctrl).astype(float))[:, col].mean()
    # ratio on the linear scale of mean normalised expression
    return float(np.expm1(xp) / max(np.expm1(xc), 1e-12))


def pseudobulk_de(Xp: np.ndarray, Xc: np.ndarray, q: float = 0.05) -> pd.DataFrame:
    lp, lc = lognorm(Xp.astype(float)), lognorm(Xc.astype(float))
    t, p = stats.ttest_ind(lp, lc, axis=0, equal_var=False)
    p = np.where(np.isnan(p), 1.0, p)
    rej, qv = benjamini_hochberg(p, q)
    sd = np.sqrt((lp.var(0, ddof=1) + lc.var(0, ddof=1)) / 2)
    d = np.where(sd > 0, (lp.mean(0) - lc.mean(0)) / np.where(sd > 0, sd, 1), 0.0)
    return pd.DataFrame({"logfc": lp.mean(0) - lc.mean(0), "d": d, "t": np.nan_to_num(t), "p": p, "q": qv, "de": rej})


def select_tfs(pd_: PerturbData, tf_targets: dict[str, dict], vocab_symbols: set[str], rng: np.random.Generator,
               max_kd_ratio: float = 0.5, min_cells: int = 50, min_targets: int = 10) -> pd.DataFrame:
    """Apply the plan's four TF criteria; returns one row per candidate with reasons."""
    counts = pd_.obs[pd_.target_col].value_counts()
    rows = []
    for tf, tg in tf_targets.items():
        n = int(counts.get(tf, 0))
        n_t = len([t for t in tg if t in vocab_symbols])
        rec = {"tf": tf, "n_cells": n, "n_targets_in_vocab": n_t, "in_vocab": tf in vocab_symbols}
        rec["kd_ratio"] = knockdown_ratio(pd_, tf, rng) if n >= min_cells and rec["in_vocab"] else np.nan
        rec["passes"] = bool(rec["in_vocab"] and n >= min_cells and n_t >= min_targets
                             and rec["kd_ratio"] <= max_kd_ratio)
        rows.append(rec)
    return pd.DataFrame(rows).sort_values(["passes", "n_cells"], ascending=False)


def subset_perturbseq(in_path, out_path, keep_targets: Iterable[str], max_cells_per_target: int = 2000,
                      max_controls: int = 50_000, seed: int = 0) -> int:
    """Shrink the genome-wide file to TF perturbations + controls (viz node)."""
    import anndata as ad

    a = ad.read_h5ad(in_path, backed="r")
    rng = np.random.default_rng(seed)
    g = a.obs["gene"].to_numpy()
    keep = []
    for t in set(keep_targets):
        r = np.flatnonzero(g == t)
        keep.append(r if len(r) <= max_cells_per_target else rng.choice(r, max_cells_per_target, replace=False))
    c = np.flatnonzero(g == CONTROL)
    keep.append(c if len(c) <= max_controls else rng.choice(c, max_controls, replace=False))
    rows = np.sort(np.concatenate(keep))
    sub = a[rows].to_memory()
    sub.write_h5ad(out_path, compression="gzip")
    return len(rows)
