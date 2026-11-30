"""Explicit multi-head attention for ``nn.TransformerEncoderLayer`` models
(UCE, Nicheformer, scGPT, toy).

PyTorch's fast path computes attention inside a fused kernel and returns only
head-averaged weights (or none), so per-head weights and head ablation need an
explicit re-implementation. :class:`explicit_attention` swaps a layer's
``self_attn`` call for a manual computation that

* records per-head weights (B, H, L, L) into ``store``, and/or
* multiplies selected heads' outputs by 0 (``head_mask``), before ``out_proj``.

The manual path is numerically checked against the module in the tests.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def manual_mha(mha: nn.MultiheadAttention, q_in, k_in, v_in, key_padding_mask=None, attn_mask=None,
               head_mask: torch.Tensor | None = None, batch_first: bool = True):
    if not batch_first:
        q_in, k_in, v_in = (t.transpose(0, 1) for t in (q_in, k_in, v_in))
    B, L, D = q_in.shape
    H = mha.num_heads
    dh = D // H
    w, b = mha.in_proj_weight, mha.in_proj_bias
    q = F.linear(q_in, w[:D], None if b is None else b[:D])
    k = F.linear(k_in, w[D:2 * D], None if b is None else b[D:2 * D])
    v = F.linear(v_in, w[2 * D:], None if b is None else b[2 * D:])
    q, k, v = (t.view(B, -1, H, dh).transpose(1, 2) for t in (q, k, v))
    scores = q @ k.transpose(-1, -2) / math.sqrt(dh)
    if attn_mask is not None:
        scores = scores + (attn_mask if attn_mask.dtype != torch.bool else
                           torch.zeros_like(attn_mask, dtype=scores.dtype).masked_fill(attn_mask, float("-inf")))
    if key_padding_mask is not None:
        kpm = key_padding_mask
        if kpm.dtype == torch.bool:
            scores = scores.masked_fill(kpm[:, None, None, :], float("-inf"))
        else:  # float masks are additive (PyTorch semantics; UCE relies on this)
            scores = scores + kpm[:, None, None, :].to(scores.dtype)
    attn = torch.softmax(scores, -1)
    out = attn @ v                                    # (B, H, L, dh)
    if head_mask is not None:
        out = out * head_mask.to(out.dtype).view(1, H, 1, 1)
    out = out.transpose(1, 2).reshape(B, L, D)
    out = mha.out_proj(out)
    if not batch_first:
        out = out.transpose(0, 1)
    return out, attn


class explicit_attention:
    """Context manager over a list of ``nn.TransformerEncoderLayer``."""

    def __init__(self, layers, store: dict | None = None, head_masks: dict[int, torch.Tensor] | None = None):
        self.layers, self.store, self.head_masks = list(layers), store, head_masks or {}
        self._orig = {}

    def __enter__(self):
        for i, layer in enumerate(self.layers):
            mha = layer.self_attn
            bf = getattr(mha, "batch_first", True)
            self._orig[i] = mha.forward

            def fwd(query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None,
                    average_attn_weights=True, is_causal=False, i=i, mha=mha, bf=bf):
                out, attn = manual_mha(mha, query, key, value, key_padding_mask, attn_mask,
                                       self.head_masks.get(i), bf)
                if self.store is not None:
                    self.store[i] = attn.detach()
                return out, None

            mha.forward = fwd
        # disable the fused fast path so self_attn is actually called
        torch.backends.mha.set_fastpath_enabled(False)
        return self

    def __exit__(self, *exc):
        for i, layer in enumerate(self.layers):
            layer.self_attn.forward = self._orig[i]
        torch.backends.mha.set_fastpath_enabled(True)
        return False
