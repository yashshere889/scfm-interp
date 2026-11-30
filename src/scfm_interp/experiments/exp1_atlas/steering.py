"""Steering check: the minimum causal test for cell-identity features.

For the 10 strongest cell-identity features (highest AUROC) of a model, clamp
the feature to its 99th-percentile activation at every gene position of cells
of a *different* type, and measure the shift of the model's own output:

* scBERT, Nicheformer: masked-gene / expected-bin prediction
* TranscriptFormer: generated counts (count head)
* CellPLM: decoder output
* UCE (and the reference arms): a cell-type classifier on the cell embedding

The clamp is an SAE-space edit: h <- h + (a_target - a_current) * W_dec[f]
(in normalised units, rescaled), so everything the SAE does not reconstruct is
left untouched.

Success: the output moves toward the target type (positive projection of the
mean output change onto mean(target) - mean(source)) and that projection beats
the 95th percentile of the same edit with random non-identity features. A
feature that never moves the output is "descriptive, not used".
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression


def clamp_patch(sae, feature: int, value: float, valid: torch.Tensor):
    W = sae.W_dec[feature].detach()

    def fn(h: torch.Tensor) -> torch.Tensor:
        shp = h.shape
        flat = h.reshape(-1, shp[-1]).float()
        cur = sae.encode(flat.to(W.device))[:, feature]
        delta = (value - cur)[:, None] * W[None] * sae.scale
        delta = delta.reshape(shp).to(h.device, h.dtype)
        m = valid.to(h.device)[..., None].to(h.dtype)
        return h + delta * m

    return fn


def readout_vector(adapter, batch, patch=None, kind: str = "expression", clf=None) -> np.ndarray:
    if kind == "expression":
        out = adapter.predict_expression(batch, patch=patch)
        v = out["values"].float()
        if v.dim() == 2 and "gene_idx" in out:
            return v.cpu().numpy()
        # per-position predictions: average per gene id over the batch's genes
        g = np.asarray(out["gene_idx_per_pos"])
        genes = np.unique(g[g >= 0])
        res = np.zeros((v.shape[0], len(genes)))
        vn = v.cpu().numpy()
        for j, gg in enumerate(genes):
            m = g == gg
            res[:, j] = np.where(m.any(1), (vn * m).sum(1) / np.maximum(m.sum(1), 1), 0.0)
        return res
    e = adapter.cell_embedding(batch, patch=patch).float().cpu().numpy()
    return clf.predict_proba(e) if clf is not None else e


def steering_effect(adapter, sae, layer: int, feature: int, value: float, src_batch, mean_src: np.ndarray,
                    mean_tgt: np.ndarray, kind: str, clf=None) -> float:
    valid = torch.from_numpy(src_batch.valid)
    base = readout_vector(adapter, src_batch, None, kind, clf)
    steered = readout_vector(adapter, src_batch, {layer: clamp_patch(sae, feature, value, valid)}, kind, clf)
    d = (steered - base).mean(0)
    axis = mean_tgt - mean_src
    return float(d @ axis / (np.linalg.norm(axis) ** 2 + 1e-12))


def fit_celltype_classifier(embeddings: np.ndarray, labels: np.ndarray) -> LogisticRegression:
    return LogisticRegression(max_iter=3000).fit(embeddings, labels)


def steering_check(adapter, sae, layer: int, features: list[int], p99: dict[int, float], target_type: dict[int, str],
                   batches_by_type: dict, kind: str, null_features: list[int], clf=None, n_null: int = 20,
                   rng=None) -> list[dict]:
    """``batches_by_type[t]`` is a tokenised Batch of cells of type t."""
    rng = rng or np.random.default_rng(0)
    means = {t: readout_vector(adapter, b, None, kind, clf).mean(0) for t, b in batches_by_type.items()}
    results = []
    for f in features:
        tgt = target_type[f]
        src = next(t for t in batches_by_type if t != tgt)
        eff = steering_effect(adapter, sae, layer, f, p99[f], batches_by_type[src], means[src], means[tgt], kind, clf)
        nulls = []
        for g in rng.choice(null_features, size=min(n_null, len(null_features)), replace=False):
            nulls.append(steering_effect(adapter, sae, layer, int(g), p99.get(int(g), p99[f]), batches_by_type[src],
                                         means[src], means[tgt], kind, clf))
        thr = float(np.quantile(nulls, 0.95)) if nulls else 0.0
        results.append({"feature": int(f), "target": tgt, "source": src, "effect": eff, "null95": thr,
                        "moved": bool(eff > 0 and eff > thr)})
    return results
