"""3d UCE (protein identity vs co-expression) and 3e scBERT (beyond gene2vec?).

UCE: RSA per layer of gene representations vs (i) ESM2 protein similarity and
(ii) co-expression in the activation corpus. A curve moving from protein to
co-expression with depth means co-expression is learned on top of protein
identity. Artifact check: shuffle the chromosome ordering of input genes
(``uce.cfg['shuffle_order']``) and measure the feature change.

scBERT: the same RSA against gene2vec input similarity; final-layer r >= 0.9
means the model mostly passes the given co-expression vocabulary through.
Attention: rebuild Performer's implicit attention from its random-feature maps,
A_hat = D^-1 phi(Q) phi(K)^T, and check it against exact softmax attention on a
512-gene subset before reading anything from it.
"""

from __future__ import annotations

import numpy as np
import torch
from einops import rearrange

from .rsa import rsa


def gene2vec_passthrough(final_layer_rep, gene2vec_sim, threshold: float = 0.9) -> dict:
    r = rsa(final_layer_rep, gene2vec_sim)
    r["passthrough"] = bool(r["rsa"] >= threshold)
    return r


@torch.no_grad()
def performer_attention(self_attn, x: torch.Tensor, subset: np.ndarray) -> dict:
    """Approximate (random-feature) and exact attention for one scBERT layer on
    a position subset. ``x`` is the normalised layer input (B, L, d)."""
    from performer_pytorch.performer_pytorch import softmax_kernel  # type: ignore

    h = self_attn.heads
    q, k = self_attn.to_q(x), self_attn.to_k(x)
    q, k = (rearrange(t, "b n (h d) -> b h n d", h=h) for t in (q, k))
    idx = torch.as_tensor(subset, device=x.device)
    q, k = q[:, :, idx], k[:, :, idx]
    fa = self_attn.fast_attention
    P = fa.projection_matrix
    qp = softmax_kernel(q, projection_matrix=P, is_query=True)
    kp = softmax_kernel(k, projection_matrix=P, is_query=False)
    A_hat = qp @ kp.transpose(-1, -2)
    A_hat = A_hat / A_hat.sum(-1, keepdim=True)
    A = torch.softmax(q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5, -1)
    corr = float(np.corrcoef(A_hat.flatten().cpu().numpy(), A.flatten().cpu().numpy())[0, 1])
    rel = float(((A_hat - A).norm() / A.norm()).item())
    return {"approx": A_hat, "exact": A, "corr": corr, "rel_error": rel, "readable": bool(corr >= 0.9)}


def chromosome_shuffle_effect(acts_ordered: np.ndarray, acts_shuffled: np.ndarray) -> float:
    """Mean |feature change| per gene token when chromosome grouping is destroyed,
    relative to the mean feature magnitude."""
    return float(np.abs(acts_ordered - acts_shuffled).mean() / (np.abs(acts_ordered).mean() + 1e-12))
