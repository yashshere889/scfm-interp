"""Gene covariates for matched nulls: expression level, annotation degree,
gene length and GC content (plus optional co-expression with a TF).

Expression level = mean log-normalised expression and detection rate in the
activation corpus; gene length and GC% from an Ensembl BioMart export
(``Gene stable ID``, ``Transcript length (including UTRs and CDS)``,
``Gene % GC content``; longest transcript per gene).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .genes import GeneIndex


def expression_stats(source, genes: GeneIndex, max_cells: int = 200_000) -> pd.DataFrame:
    s1 = np.zeros(len(genes))
    det = np.zeros(len(genes))
    n = 0
    for X, var_idx, _ids, _obs in source:
        X = np.asarray(X, dtype=float)
        tot = X.sum(1, keepdims=True)
        tot[tot == 0] = 1
        L = np.log1p(X / tot * 1e4)
        ok = var_idx >= 0
        np.add.at(s1, var_idx[ok], L[:, ok].sum(0))
        np.add.at(det, var_idx[ok], (X[:, ok] > 0).sum(0))
        n += len(X)
        if n >= max_cells:
            break
    return pd.DataFrame({"mean_logexpr": s1 / max(n, 1), "detection": det / max(n, 1)},
                        index=pd.Index(genes.symbol, name="symbol"))


def sequence_covariates(path: str | Path, genes: GeneIndex) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    cols = {c.lower(): c for c in df.columns}
    gid = cols["gene stable id"]
    ln = next(c for k, c in cols.items() if k.startswith("transcript length"))
    gc = next(c for k, c in cols.items() if "gc content" in k)
    df = df.sort_values(ln).drop_duplicates(gid, keep="last")
    idx = genes.lookup(df[gid].astype(str), "ensembl")
    df = df[idx >= 0]
    sym = [genes.symbol[i] for i in idx[idx >= 0]]
    return pd.DataFrame({"gene_length": df[ln].to_numpy(float), "gc_content": df[gc].to_numpy(float)},
                        index=pd.Index(sym, name="symbol"))


def build_covariates(expr: pd.DataFrame, seq: pd.DataFrame | None, degree: dict) -> pd.DataFrame:
    cov = expr.copy()
    cov["annotation_degree"] = [degree.get(g, 0) for g in cov.index]
    if seq is not None:
        cov = cov.join(seq, how="left")
        for c in ("gene_length", "gc_content"):
            cov[c] = cov[c].fillna(cov[c].median())
    cov = cov[~cov.index.duplicated()]
    return cov


def coexpression_with(Xlog: np.ndarray, symbols: list[str], tf: str) -> pd.Series:
    """|Pearson r| of every gene with the TF across control cells."""
    j = symbols.index(tf)
    x = Xlog - Xlog.mean(0)
    sd = x.std(0)
    sd[sd == 0] = np.inf
    r = (x * x[:, [j]]).mean(0) / (sd * sd[j])
    return pd.Series(np.abs(np.nan_to_num(r)), index=symbols)
