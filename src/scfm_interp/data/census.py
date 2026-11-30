"""Activation corpus from the CellxGene Census.

Plan (shared pipeline step 2): ~2 million cells across at least 20 tissues,
excluding every cell line and donor used in the CRISPRi tests. Sampling is
stratified over ``tissue_general`` (equal quotas, redistributed when a tissue
has too few cells), primary data only, normal tissue.

Run :func:`sample_census` on a **viz node** (barklaviz1/2): Barkla guidance is
that data transfers belong there, and compute-node internet access is not
documented. It writes ``part_XXXXX.h5ad`` (raw counts; var = feature_id /
feature_name) plus ``sample_manifest.json``. :class:`AnnDataSource` streams the
parts during jobs.

A deterministic ``holdout`` flag (hash of the Census soma_joinid) reserves the
50,000 held-out cells used for cross-model universality (Experiment 1), so they
never enter SAE training.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pandas as pd

from ..utils.log import get_logger
from .genes import GeneIndex

log = get_logger("scfm.census")

OBS_COLS = ["soma_joinid", "dataset_id", "donor_id", "assay", "cell_type", "cell_type_ontology_term_id",
            "tissue", "tissue_general", "suspension_type", "disease", "sex", "development_stage"]


def is_holdout(joinid: np.ndarray, frac: float) -> np.ndarray:
    h = np.array([int(hashlib.md5(str(int(j)).encode()).hexdigest()[:8], 16) for j in joinid])
    return (h / 0xFFFFFFFF) < frac


def sample_census(out_dir: str | Path, n_cells: int = 2_000_000, min_tissues: int = 20,
                  census_version: str = "2025-01-30", exclude_dataset_ids: Sequence[str] = (),
                  exclude_donor_ids: Sequence[str] = (), holdout_cells: int = 50_000,
                  part_size: int = 50_000, seed: int = 0) -> dict:
    import cellxgene_census  # type: ignore

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    with cellxgene_census.open_soma(census_version=census_version) as census:
        hs = census["census_data"]["homo_sapiens"]
        obs = hs.obs.read(value_filter="is_primary_data == True and disease == 'normal'",
                          column_names=OBS_COLS).concat().to_pandas()
        n0 = len(obs)
        obs = obs[~obs["dataset_id"].isin(exclude_dataset_ids) & ~obs["donor_id"].isin(exclude_donor_ids)]
        # cell lines are not 'normal' primary tissue in Census, but be explicit:
        obs = obs[~obs["cell_type"].str.contains("cell line", case=False, na=False)]
        tissues = obs["tissue_general"].value_counts()
        if len(tissues) < min_tissues:
            raise RuntimeError(f"only {len(tissues)} tissues available (< {min_tissues})")
        quota = _stratified_quota(tissues, n_cells)
        pick = []
        for t, q in quota.items():
            ids = obs.index[obs["tissue_general"] == t].to_numpy()
            pick.append(rng.choice(ids, size=min(q, len(ids)), replace=False))
        sel = obs.loc[np.concatenate(pick)].sample(frac=1.0, random_state=seed)
        hold_frac = holdout_cells / len(sel)
        sel["holdout"] = is_holdout(sel["soma_joinid"].to_numpy(), hold_frac)
        var = hs.ms["RNA"].var.read(column_names=["soma_joinid", "feature_id", "feature_name"]).concat().to_pandas()
        GeneIndex.from_var(var.set_index("feature_id"), symbol_col="feature_name").save(out / "gene_index.tsv")
        parts = []
        for p, s in enumerate(range(0, len(sel), part_size)):
            chunk = sel.iloc[s:s + part_size]
            path = out / f"part_{p:05d}.h5ad"
            if not path.exists():
                ad = cellxgene_census.get_anndata(census, organism="Homo sapiens",
                                                  obs_coords=np.sort(chunk["soma_joinid"].to_numpy()),
                                                  column_names={"obs": OBS_COLS})
                ad.obs = ad.obs.merge(chunk[["soma_joinid", "holdout"]], on="soma_joinid", how="left")
                ad.obs.index = pd.Index(ad.obs["soma_joinid"].astype(str).to_numpy(), name=None)
                ad.var.index = pd.Index(ad.var["feature_id"].astype(str).to_numpy(), name=None)
                ad.write_h5ad(path, compression="gzip")
            parts.append(path.name)
            log.info("wrote %s", path)
    man = {"census_version": census_version, "n_cells": int(len(sel)), "n_candidates": int(n0),
           "tissues": {k: int(v) for k, v in sel["tissue_general"].value_counts().items()},
           "n_holdout": int(sel["holdout"].sum()), "parts": parts,
           "excluded_datasets": list(exclude_dataset_ids), "excluded_donors": list(exclude_donor_ids)}
    (out / "sample_manifest.json").write_text(json.dumps(man, indent=2))
    return man


def _stratified_quota(counts: pd.Series, total: int) -> dict:
    quota = {t: 0 for t in counts.index}
    remaining, avail = total, counts.copy()
    while remaining > 0 and len(avail):
        each = max(1, remaining // len(avail))
        for t in list(avail.index):
            take = min(each, int(avail[t]) - quota[t], remaining)
            quota[t] += take
            remaining -= take
            if quota[t] >= counts[t]:
                avail = avail.drop(t)
            if remaining == 0:
                break
    return quota


class AnnDataSource:
    """Iterate (X, var_gene_idx, cell_ids, obs) chunks over h5ad files.

    ``split``: "train" (holdout == False), "holdout", or "all". Cell ids are
    the Census ``soma_joinid`` (or row numbers when absent).
    """

    def __init__(self, files: Sequence[str | Path], genes: GeneIndex, batch_cells: int = 64,
                 split: str = "all", max_cells: int | None = None, obs_filter=None, shuffle_files: bool = False,
                 seed: int = 0):
        self.files = [Path(f) for f in files]
        self.genes = genes
        self.bs = batch_cells
        self.split = split
        self.max_cells = max_cells
        self.obs_filter = obs_filter
        self.rng = np.random.default_rng(seed)
        if shuffle_files:
            self.rng.shuffle(self.files)

    def __iter__(self) -> Iterator:
        import anndata as ad

        n = 0
        for f in self.files:
            a = ad.read_h5ad(f, backed="r")
            obs = a.obs
            keep = np.ones(len(obs), bool)
            if self.split != "all" and "holdout" in obs:
                keep &= obs["holdout"].to_numpy().astype(bool) == (self.split == "holdout")
            if self.obs_filter is not None:
                keep &= np.asarray(self.obs_filter(obs), bool)
            rows = np.flatnonzero(keep)
            var_idx = self.genes.lookup(a.var_names, "ensembl")
            ids = obs["soma_joinid"].to_numpy() if "soma_joinid" in obs else np.arange(len(obs))
            for s in range(0, len(rows), self.bs):
                r = rows[s:s + self.bs]
                X = a.X[r]
                X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
                yield X, var_idx, ids[r], obs.iloc[r]
                n += len(r)
                if self.max_cells and n >= self.max_cells:
                    return


def corpus_files(paths, name: str = "census_sample") -> list[Path]:
    root = paths.raw_data / name
    return sorted(root.glob("part_*.h5ad"))
