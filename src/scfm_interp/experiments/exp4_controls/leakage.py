"""Leakage checks.

* dataset-id overlap: Perturb-seq / held-out spatial dataset ids vs each
  model's pretraining corpus manifest (Census dataset ids, SpatialCorpus-110M
  list, CellPLM's training list), where published;
* expression-profile matching: for each test cell, maximum Pearson correlation
  of its log-normalised profile (shared genes) with a sample of the
  pretraining corpus; cells above the threshold (default r >= 0.98) are
  flagged as probable duplicates. Results are reported with and without them.
"""

from __future__ import annotations

import numpy as np


def dataset_overlap(test_ids, corpus_ids) -> dict:
    t, c = set(map(str, test_ids)), set(map(str, corpus_ids))
    return {"overlap": sorted(t & c), "n_overlap": len(t & c), "n_test": len(t)}


def profile_duplicates(test_log: np.ndarray, corpus_log: np.ndarray, threshold: float = 0.98, block: int = 4096) -> np.ndarray:
    def z(x):
        x = x - x.mean(1, keepdims=True)
        return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)

    zt, zc = z(test_log.astype(np.float32)), z(corpus_log.astype(np.float32))
    best = np.full(len(zt), -1.0, np.float32)
    for s in range(0, len(zc), block):
        best = np.maximum(best, (zt @ zc[s:s + block].T).max(1))
    return best >= threshold
