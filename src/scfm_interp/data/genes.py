"""Shared gene namespace.

All seven models tokenise genes differently (Ensembl ids, upper-case symbols,
a fixed gene2vec panel, ortholog-merged tokens). Everything downstream
(activation metadata, ground truth, matched nulls) uses one integer index into
a :class:`GeneIndex` of human Ensembl gene ids, built once from the CellxGene
Census ``var`` table (``feature_id``, ``feature_name``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


@dataclass
class GeneIndex:
    ensembl: list[str]
    symbol: list[str]
    _e2i: dict = field(default_factory=dict, repr=False)
    _s2i: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self._e2i = {e: i for i, e in enumerate(self.ensembl)}
        s2i: dict = {}
        for i, s in enumerate(self.symbol):
            if isinstance(s, str) and s:
                s2i.setdefault(s.upper(), i)  # first occurrence wins for duplicated symbols
        self._s2i = s2i

    def __len__(self) -> int:
        return len(self.ensembl)

    def idx(self, ensembl_id: str) -> int:
        return self._e2i.get(ensembl_id.split(".")[0], -1)

    def idx_symbol(self, symbol: str) -> int:
        return self._s2i.get(str(symbol).upper(), -1)

    def lookup(self, ids: Iterable[str], kind: str = "ensembl") -> np.ndarray:
        f = self.idx if kind == "ensembl" else self.idx_symbol
        return np.array([f(x) for x in ids], dtype=np.int64)

    def to_symbols(self, idx: Sequence[int]) -> list[str]:
        return [self.symbol[i] if i >= 0 else "" for i in idx]

    def to_ensembl(self, idx: Sequence[int]) -> list[str]:
        return [self.ensembl[i] if i >= 0 else "" for i in idx]

    def save(self, path: str | Path) -> None:
        pd.DataFrame({"ensembl": self.ensembl, "symbol": self.symbol}).to_csv(path, sep="\t", index=False)

    @classmethod
    def load(cls, path: str | Path) -> "GeneIndex":
        df = pd.read_csv(path, sep="\t")
        return cls(df["ensembl"].astype(str).tolist(), df["symbol"].fillna("").astype(str).tolist())

    @classmethod
    def from_var(cls, var: pd.DataFrame, id_col: str | None = None, symbol_col: str = "feature_name") -> "GeneIndex":
        ids = var[id_col] if id_col else var.index
        ids = [str(x).split(".")[0] for x in ids]
        sym = var[symbol_col].astype(str).tolist() if symbol_col in var else [""] * len(ids)
        return cls(ids, sym)

    @classmethod
    def synthetic(cls, n: int) -> "GeneIndex":
        return cls([f"ENSG{i:011d}" for i in range(n)], [f"G{i}" for i in range(n)])
