"""Negative controls on real data.

* sham knockdowns: non-targeting guides relabelled as TFs. Non-targeting cells
  are split by guide (``sgID_AB``, or random halves when absent); each sham
  "TF" borrows a real TF's target set. Its hit rate estimates the
  false-positive floor of the test on real data.
* shuffled TF labels: each TF is scored against another TF's targets.
* random-initialisation twins: ModelAdapter.random_twin through the full
  pipeline (configs/models/*_rand are created by the CLI with --random-init).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ...data.perturbseq import CONTROL


def sham_labels(obs: pd.DataFrame, n_sham: int, cells_per_sham: int, rng, guide_col: str = "sgID_AB") -> pd.Series:
    """Return a copy of obs['gene'] where ``n_sham`` groups of control cells are
    relabelled ``SHAM_<i>`` (disjoint, guide-coherent when guides are known)."""
    lab = obs["gene"].astype(str).copy()
    ctrl = np.flatnonzero(lab.to_numpy() == CONTROL)
    if guide_col in obs:
        guides = obs[guide_col].to_numpy()[ctrl]
        groups = [ctrl[guides == g] for g in rng.permutation(np.unique(guides))]
        groups = [g for g in groups if len(g) >= cells_per_sham // 2]
    else:
        perm = rng.permutation(ctrl)
        groups = [perm[i:i + cells_per_sham] for i in range(0, len(perm), cells_per_sham)]
    # keep enough controls unlabelled to serve as matched controls
    for i, g in enumerate(groups[: min(n_sham, max(0, len(groups) - 2))]):
        lab.iloc[g[:cells_per_sham]] = f"SHAM_{i}"
    return lab


def borrow_targets(sham_names, network: dict, rng) -> dict:
    tfs = list(network)
    return {s: network[tfs[int(rng.integers(len(tfs)))]] for s in sham_names}


def shuffled_networks(network: dict, rng) -> dict:
    tfs = list(network)
    perm = rng.permutation(tfs)
    return {a: network[b] for a, b in zip(tfs, perm) if a != b}
