"""Feature matching across seeds / models by decoder or activation similarity."""

from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def max_cosine(A: torch.Tensor, B: torch.Tensor, block: int = 4096) -> torch.Tensor:
    """For each row of A, max cosine similarity to any row of B (blockwise)."""
    A = torch.nn.functional.normalize(A.float(), dim=1)
    B = torch.nn.functional.normalize(B.float(), dim=1)
    out = []
    for s in range(0, len(A), block):
        out.append((A[s:s + block] @ B.T).max(1).values)
    return torch.cat(out)


def seed_stability(decoders: list[torch.Tensor], threshold: float = 0.7) -> dict:
    """Share of features matched across seeds at decoder cosine >= threshold.

    For every ordered pair (i, j) of seeds, compute the fraction of features of
    seed i whose best match in seed j has cosine >= threshold; report the mean
    and the per-pair values. Also report the share matched in *all* other seeds.
    """
    n = len(decoders)
    pair = {}
    all_mask = []
    for i in range(n):
        masks = []
        for j in range(n):
            if i == j:
                continue
            m = max_cosine(decoders[i], decoders[j]) >= threshold
            pair[f"{i}->{j}"] = m.float().mean().item()
            masks.append(m)
        if masks:
            all_mask.append(torch.stack(masks).all(0).float().mean().item())
    return {"mean_pairwise": float(np.mean(list(pair.values()))) if pair else float("nan"),
            "matched_in_all": float(np.mean(all_mask)) if all_mask else float("nan"), "pairs": pair}


def activation_correlation_match(acts_a: np.ndarray, acts_b: np.ndarray, threshold: float = 0.5,
                                 block: int = 2048) -> dict:
    """Match features of two models by Pearson correlation of activations on the
    same units (cells, or (cell, gene) pairs). Returns best partner + r per
    feature of A. Used for cross-model universality (Experiment 1)."""
    def z(x):
        x = x - x.mean(0)
        sd = x.std(0)
        sd[sd == 0] = np.inf
        return x / sd

    za, zb = z(acts_a.astype(np.float32)), z(acts_b.astype(np.float32))
    n = len(za)
    best = np.zeros(za.shape[1], dtype=np.int64)
    best_r = np.full(za.shape[1], -np.inf, dtype=np.float32)
    for s in range(0, za.shape[1], block):
        r = (za[:, s:s + block].T @ zb) / n
        best[s:s + block] = r.argmax(1)
        best_r[s:s + block] = r.max(1)
    return {"partner": best, "r": best_r, "matched": best_r >= threshold}
