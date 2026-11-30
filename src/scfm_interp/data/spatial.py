"""Held-out spatial datasets (Experiment 3a/3b) and niche summaries.

Each dataset is an h5ad with raw counts, ``obsm['spatial']`` coordinates,
``obs['cell_type']`` and a section/sample key. Niche labels: if absent, they
are defined as k-means clusters (k = n_niches) of each cell's neighbourhood
cell-type composition (radius or kNN), the standard construction. The
composition itself is kept as the "composition-matched null" predictor for H4.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors


def neighbourhood_composition(coords: np.ndarray, cell_types: np.ndarray, k: int = 20,
                              sections: np.ndarray | None = None) -> pd.DataFrame:
    types = pd.Categorical(cell_types)
    onehot = np.eye(len(types.categories))[types.codes]
    comp = np.zeros_like(onehot, dtype=float)
    sections = np.zeros(len(coords)) if sections is None else np.asarray(sections)
    for s in np.unique(sections):
        idx = np.flatnonzero(sections == s)
        nn = NearestNeighbors(n_neighbors=min(k + 1, len(idx))).fit(coords[idx])
        _, nb = nn.kneighbors(coords[idx])
        comp[idx] = onehot[idx][nb[:, 1:]].mean(1)  # exclude self
    return pd.DataFrame(comp, columns=[f"comp_{c}" for c in types.categories])


def niche_labels(comp: pd.DataFrame, n_niches: int = 10, seed: int = 0) -> np.ndarray:
    return KMeans(n_niches, n_init=10, random_state=seed).fit_predict(comp.to_numpy())


def knn_indices(coords: np.ndarray, k: int = 10) -> np.ndarray:
    nn = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    return nn.kneighbors(coords)[1][:, 1:]


def shuffle_coords_within_type(coords: np.ndarray, cell_types: np.ndarray, rng: np.random.Generator,
                               sections: np.ndarray | None = None) -> np.ndarray:
    """Null for 3a: permute coordinates among cells of the same type (and
    section) - composition kept, geometry broken."""
    out = coords.copy()
    sections = np.zeros(len(coords)) if sections is None else np.asarray(sections)
    for s in np.unique(sections):
        for t in np.unique(cell_types):
            idx = np.flatnonzero((cell_types == t) & (sections == s))
            out[idx] = coords[rng.permutation(idx)]
    return out
