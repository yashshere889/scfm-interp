"""Experiment 1: per-feature statistics and the five-class taxonomy (H1).

Inputs: one layer's 10M-token analysis cache (activations + per-token
metadata: cell id, shared gene id, position) and the frozen SAE.

Per feature we compute
* gene profile: mean activation per gene over that gene's tokens -> top genes;
* cell profile: mean activation over a cell's sampled tokens -> top cells and
  one-vs-rest AUROC for every CellxGene cell type;
* technical covariates: |Spearman rho| of the cell profile with library size,
  % mitochondrial reads; of the gene profile with gene length and GC content;
  correlation ratio (eta) with assay and dataset id;
* architecture covariates: |rho| with token position; eta with chromosome for
  UCE (genes are grouped by chromosome); for Nicheformer, whether the feature
  is carried by context positions (cached separately, see ``context_share``).

Classification (multi-label, plus one primary class with this priority so that
artefacts are never called biology):
  architecture_artifact > technical > cell_identity > gene_family_pathway > unexplained
Thresholds follow the plan: AUROC >= 0.8; |rho| >= 0.5; enrichment at BH 5%
with both hypergeometric and matched-null p-values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score

from ...sae.metrics import encode_all
from ...stats import benjamini_hochberg, hypergeom_enrichment, matched_null_enrichment

CLASSES = ["architecture_artifact", "technical", "cell_identity", "gene_family_pathway", "unexplained"]


@dataclass
class FeatureTables:
    gene_profile: pd.DataFrame      # genes x features (mean activation per gene)
    cell_profile: pd.DataFrame      # cells x features (mean activation per cell)
    token_pos_rho: np.ndarray       # |rho| with position, per feature
    firing_rate: np.ndarray


def feature_tables(sae, acts: np.ndarray, meta: np.ndarray, gene_symbols, batch: int = 65_536,
                   max_cells: int = 200_000) -> FeatureTables:
    """Aggregate SAE codes over the cache. ``meta`` columns: cell, gene, pos."""
    F = sae.cfg.n_features
    cells, cinv = np.unique(meta[:, 0], return_inverse=True)
    genes, ginv = np.unique(meta[:, 1], return_inverse=True)
    keep_cells = np.arange(len(cells)) if len(cells) <= max_cells else np.sort(
        np.random.default_rng(0).choice(len(cells), max_cells, replace=False))
    cell_keep_mask = np.isin(cinv, keep_cells)
    remap = -np.ones(len(cells), int)
    remap[keep_cells] = np.arange(len(keep_cells))
    g_sum = np.zeros((len(genes), F), np.float64)
    g_n = np.zeros(len(genes))
    c_sum = np.zeros((len(keep_cells), F), np.float32)
    c_n = np.zeros(len(keep_cells))
    fire = np.zeros(F)
    pos_x, pos_cache = [], []
    for s in range(0, len(acts), batch):
        h = encode_all(sae, acts[s:s + batch])
        gi, ci = ginv[s:s + batch], cinv[s:s + batch]
        np.add.at(g_sum, gi, h)
        np.add.at(g_n, gi, 1)
        km = cell_keep_mask[s:s + batch]
        np.add.at(c_sum, remap[ci[km]], h[km])
        np.add.at(c_n, remap[ci[km]], 1)
        fire += (h > 0).sum(0)
        if len(pos_x) < 4:  # position correlation on a subsample
            pos_x.append(meta[s:s + batch, 2])
            pos_cache.append(h)
    P = np.concatenate(pos_x)
    H = np.concatenate(pos_cache)
    rho = np.array([abs(stats.spearmanr(P, H[:, f]).statistic) if H[:, f].std() > 0 else 0.0 for f in range(F)])
    gp = pd.DataFrame(g_sum / np.maximum(g_n, 1)[:, None], index=[gene_symbols[g] if g >= 0 else "" for g in genes])
    cp = pd.DataFrame(c_sum / np.maximum(c_n, 1)[:, None], index=cells[keep_cells])
    return FeatureTables(gp, cp, np.nan_to_num(rho), fire / len(acts))


def top_genes(gene_profile: pd.DataFrame, n: int = 50) -> dict[int, list[str]]:
    gp = gene_profile[gene_profile.index != ""]
    return {f: gp[f].nlargest(n).index[gp[f].nlargest(n) > 0].tolist() for f in gp.columns}


def cell_type_auroc(cell_profile: pd.DataFrame, cell_types: pd.Series, min_cells: int = 50) -> pd.DataFrame:
    """features x cell types AUROC (one-vs-rest)."""
    ct = cell_types.reindex(cell_profile.index)
    ok = ct.notna()
    X, y = cell_profile[ok].to_numpy(), ct[ok].astype(str).to_numpy()
    out = {}
    for t in pd.Series(y).value_counts()[lambda s: s >= min_cells].index:
        lab = y == t
        out[t] = [roc_auc_score(lab, X[:, f]) if X[:, f].std() > 0 else 0.5 for f in range(X.shape[1])]
    return pd.DataFrame(out, index=cell_profile.columns)


def technical_scores(cell_profile: pd.DataFrame, gene_profile: pd.DataFrame, cell_cov: pd.DataFrame,
                     gene_cov: pd.DataFrame) -> pd.DataFrame:
    """|rho| / eta per feature for every technical covariate."""
    res = {}
    cc = cell_cov.reindex(cell_profile.index)
    for c in cc.columns:
        v = cc[c]
        if v.dtype.kind in "biuf":
            res[c] = [_abs_spearman(v.to_numpy(float), cell_profile[f].to_numpy()) for f in cell_profile.columns]
        else:
            res[c] = [_eta(v.astype(str).to_numpy(), cell_profile[f].to_numpy()) for f in cell_profile.columns]
    gc = gene_cov.reindex(gene_profile.index)
    for c in gc.columns:
        res[c] = [_abs_spearman(gc[c].to_numpy(float), gene_profile[f].to_numpy()) for f in gene_profile.columns]
    return pd.DataFrame(res, index=cell_profile.columns)


def _abs_spearman(a, b):
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 10 or np.std(b[ok]) == 0 or np.std(a[ok]) == 0:
        return 0.0
    return float(abs(stats.spearmanr(a[ok], b[ok]).statistic))


def _eta(cat, y):
    """Correlation ratio: sqrt(between-group / total variance)."""
    ok = ~pd.isna(cat)
    cat, y = cat[ok], y[ok]
    tot = ((y - y.mean()) ** 2).sum()
    if tot == 0:
        return 0.0
    between = sum(len(y[cat == c]) * (y[cat == c].mean() - y.mean()) ** 2 for c in np.unique(cat))
    return float(np.sqrt(between / tot))


def enrichment_calls(tops: dict[int, list[str]], gene_sets: dict, universe, strata: pd.Series, cfg: dict,
                     rng=None) -> pd.DataFrame:
    """Per-feature best annotation; enriched if hypergeom AND matched-null pass BH."""
    rows = []
    for f, genes in tops.items():
        if len(genes) < 3:
            continue
        hg = hypergeom_enrichment(genes, gene_sets, universe, cfg["min_set_size"], cfg["max_set_size"])
        if hg.empty:
            continue
        cand = hg.nsmallest(20, "p_hypergeom")
        mn = matched_null_enrichment(genes, gene_sets, strata, n_null=cfg["n_matched_null"], rng=rng,
                                     sets_to_test=cand["set"].tolist())
        cand = cand.merge(mn[["set", "p_matched"]], on="set")
        cand["feature"] = f
        rows.append(cand)
    if not rows:
        return pd.DataFrame(columns=["feature", "set", "p_hypergeom", "p_matched", "q", "enriched"])
    df = pd.concat(rows, ignore_index=True)
    p = np.maximum(df["p_hypergeom"], df["p_matched"])  # both must pass -> test the larger
    rej, q = benjamini_hochberg(p, cfg["enrichment_fdr"])
    df["q"], df["enriched"] = q, rej
    return df


def classify_features(n_features: int, auroc: pd.DataFrame, tech: pd.DataFrame, enrich: pd.DataFrame,
                      arch: pd.DataFrame, auroc_min: float = 0.8, rho_min: float = 0.5) -> pd.DataFrame:
    labels = pd.DataFrame(False, index=range(n_features), columns=CLASSES[:-1])
    if not auroc.empty:
        labels["cell_identity"] = (auroc.max(1) >= auroc_min).reindex(labels.index, fill_value=False)
    if not tech.empty:
        labels["technical"] = (tech.max(1) >= rho_min).reindex(labels.index, fill_value=False)
    if not enrich.empty:
        enr = enrich[enrich.enriched].groupby("feature").size() > 0
        labels["gene_family_pathway"] = enr.reindex(labels.index, fill_value=False)
    if not arch.empty:
        labels["architecture_artifact"] = (arch.max(1) >= rho_min).reindex(labels.index, fill_value=False)
    primary = []
    for _, r in labels.iterrows():
        primary.append(next((c for c in CLASSES[:-1] if r[c]), "unexplained"))
    labels["primary"] = primary
    labels["best_cell_type"] = auroc.idxmax(1).reindex(labels.index) if not auroc.empty else None
    labels["best_auroc"] = auroc.max(1).reindex(labels.index) if not auroc.empty else np.nan
    return labels


def class_shares_with_ci(per_seed_labels: list[pd.DataFrame]) -> pd.DataFrame:
    """Share of features per primary class, mean and 95% interval across SAE seeds."""
    shares = pd.DataFrame([l["primary"].value_counts(normalize=True).reindex(CLASSES, fill_value=0)
                           for l in per_seed_labels])
    m = shares.mean()
    if len(shares) > 1:
        t = stats.t.ppf(0.975, len(shares) - 1)
        half = t * shares.std(ddof=1) / np.sqrt(len(shares))
    else:
        half = pd.Series(np.nan, index=shares.columns)
    return pd.DataFrame({"share": m, "lower": m - half, "upper": m + half})


def features_per_cell_type(auroc: pd.DataFrame, auroc_min: float = 0.8) -> pd.Series:
    return (auroc >= auroc_min).sum(0).sort_values(ascending=False)


def encoding_mode(feature: int, cell_type: str, top: list[str], markers: dict[str, set],
                  cell_profile: pd.DataFrame, expr_markers_other: pd.Series | None = None) -> str:
    """direct: top genes are the type's markers; negative: activation tracks the
    *absence* of other types' markers; proxy: neither (indirect correlate)."""
    own = markers.get(cell_type, set())
    if own and len(set(top[:20]) & own) >= 3:
        return "direct"
    if expr_markers_other is not None:
        a = cell_profile[feature].reindex(expr_markers_other.index)
        r = stats.spearmanr(a, expr_markers_other, nan_policy="omit").statistic
        if r is not None and r <= -0.5:
            return "negative"
    return "proxy"


def depth_profile(per_layer_labels: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Share of each primary class by layer (molecular machinery -> programmes)."""
    return pd.DataFrame({l: lab["primary"].value_counts(normalize=True).reindex(CLASSES, fill_value=0)
                         for l, lab in sorted(per_layer_labels.items())}).T


def h1_pass(labels_best_layer: pd.DataFrame, steering_successes: int, prereg: dict) -> dict:
    h = prereg["hypotheses"]["H1"]
    share = float(labels_best_layer["primary"].isin(["cell_identity", "gene_family_pathway"]).mean())
    return {"annotated_share": share, "steering_successes": steering_successes,
            "pass": share >= h["min_annotated_share"] and steering_successes >= h["min_steering_successes"]}
