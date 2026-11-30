"""Shared vocabulary check (Datasets section).

Before scoring, list the CRISPRi targets and TFs present in each model's
vocabulary; all models are scored on the intersection, so no model looks
better by covering easier genes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .genes import GeneIndex


def vocabulary_table(vocabs: dict[str, np.ndarray], genes: GeneIndex, tfs=(), targets=()) -> pd.DataFrame:
    tfs, targets = set(tfs), set(targets)
    rows = []
    shared = None
    for name, v in vocabs.items():
        syms = set(genes.to_symbols(v))
        shared = syms if shared is None else shared & syms
        rows.append({"model": name, "n_genes": len(syms), "n_tfs": len(tfs & syms),
                     "n_targets": len(targets & syms)})
    shared = shared or set()
    rows.append({"model": "SHARED", "n_genes": len(shared), "n_tfs": len(tfs & shared),
                 "n_targets": len(targets & shared)})
    return pd.DataFrame(rows)


def shared_symbols(vocabs: dict[str, np.ndarray], genes: GeneIndex) -> set[str]:
    out = None
    for v in vocabs.values():
        s = set(genes.to_symbols(v)) - {""}
        out = s if out is None else out & s
    return out or set()
