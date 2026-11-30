"""Annotation sets for feature enrichment (Experiment 1 / H1).

GO and Reactome as GMT files (symbol-based), HGNC gene families from
``hgnc_complete_set.txt`` (``gene_group`` column, '|'-separated), CellxGene
cell-type labels from obs. ``annotation_degree`` is the number of sets a gene
belongs to - the covariate the plan matches on because GO favours well-studied
genes.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd


def load_gmt(path: str | Path, prefix: str = "", min_size: int = 5, max_size: int = 500) -> dict[str, set]:
    out = {}
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            genes = {g for g in parts[2:] if g}
            if min_size <= len(genes) <= max_size:
                out[prefix + parts[0]] = genes
    return out


def load_hgnc_families(path: str | Path, min_size: int = 3) -> dict[str, set]:
    df = pd.read_csv(path, sep="\t", usecols=["symbol", "gene_group"], dtype=str).dropna()
    fam: dict[str, set] = {}
    for sym, groups in df.itertuples(index=False):
        for g in str(groups).split("|"):
            fam.setdefault("HGNC:" + g.strip(), set()).add(sym)
    return {k: v for k, v in fam.items() if len(v) >= min_size}


# canonical families named in H1, defined by symbol patterns as a fallback/check
FAMILY_PATTERNS = {
    "FAM:ribosomal": r"^RP[SL]\d",
    "FAM:mitochondrial": r"^MT-",
    "FAM:HLA": r"^HLA-",
}


def pattern_families(symbols) -> dict[str, set]:
    s = pd.Series(list(symbols))
    return {k: set(s[s.str.match(p)]) for k, p in FAMILY_PATTERNS.items()}


def annotation_degree(gene_sets: dict[str, set]) -> Counter:
    c: Counter = Counter()
    for gs in gene_sets.values():
        c.update(gs)
    return c


def load_all(cfg_paths: dict, symbols) -> dict[str, set]:
    sets: dict[str, set] = {}
    if cfg_paths.get("go_gmt"):
        sets.update(load_gmt(cfg_paths["go_gmt"], "GO:"))
    if cfg_paths.get("reactome_gmt"):
        sets.update(load_gmt(cfg_paths["reactome_gmt"], "REACTOME:"))
    if cfg_paths.get("hgnc"):
        sets.update(load_hgnc_families(cfg_paths["hgnc"]))
    sets.update(pattern_families(symbols))
    return sets
