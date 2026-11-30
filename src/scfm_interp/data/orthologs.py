"""Ensembl BioMart human-mouse orthologs (one-to-one only; H5 test)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_one2one(path: str | Path) -> pd.DataFrame:
    """BioMart export with columns: Gene stable ID, Mouse gene stable ID,
    Mouse homology type (and optionally gene names). Returns human_ensembl,
    mouse_ensembl[, human_symbol, mouse_symbol]."""
    df = pd.read_csv(path, sep="\t")
    cols = {c.lower(): c for c in df.columns}
    h = cols.get("gene stable id", cols.get("human_ensembl"))
    m = cols.get("mouse gene stable id", cols.get("mouse_ensembl"))
    t = cols.get("mouse homology type", cols.get("homology_type"))
    out = df[[h, m] + ([t] if t else [])].rename(columns={h: "human_ensembl", m: "mouse_ensembl"})
    if t:
        out = out[out[t] == "ortholog_one2one"].drop(columns=[t])
    out = out.dropna().drop_duplicates()
    # enforce one-to-one in both directions
    out = out[~out["human_ensembl"].duplicated(keep=False) & ~out["mouse_ensembl"].duplicated(keep=False)]
    return out.reset_index(drop=True)
