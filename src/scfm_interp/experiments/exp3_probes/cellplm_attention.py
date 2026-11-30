"""3a. CellPLM: what does cell-cell attention track? (H4)

1. On held-out spatial sections, per layer and head, regress attention weight
   W_ij on (i) physical distance, (ii) cell-type similarity (same type), (iii)
   same sample/batch; report each predictor's variance share alone (R^2 of the
   single-predictor regression on sampled pairs).
2. Null: shuffle coordinates within cell type (composition kept, geometry
   broken) and recompute the distance share.
3. Causal: mask attention to each cell's 10 nearest spatial neighbours vs to
   10 random same-type cells; compare the rise in decoder reconstruction loss.
   If masking neighbours costs no more than masking random same-type cells,
   the model is not using space.
4. Run the same cells as dissociated input (no coordinates) and repeat 1.
"""

from __future__ import annotations

import numpy as np
import torch

from ...data.spatial import knn_indices, shuffle_coords_within_type
from ...models.cellplm import flow_attention_matrix, masked_flow_attention


def sample_pairs(n: int, n_pairs: int, rng) -> tuple[np.ndarray, np.ndarray]:
    i = rng.integers(0, n, n_pairs)
    j = rng.integers(0, n, n_pairs)
    keep = i != j
    return i[keep], j[keep]


def predictor_shares(W: torch.Tensor, coords, cell_types, batches, rng, n_pairs: int = 200_000) -> list[dict]:
    """W: (H, N, N). Returns per head the single-predictor R^2 of each predictor."""
    N = W.shape[-1]
    i, j = sample_pairs(N, n_pairs, rng)
    dist = np.linalg.norm(coords[i] - coords[j], axis=1)
    same_t = (cell_types[i] == cell_types[j]).astype(float)
    same_b = (batches[i] == batches[j]).astype(float)
    out = []
    for h in range(W.shape[0]):
        y = W[h].cpu().numpy()[i, j]
        rec = {"head": h}
        for name, x in (("distance", np.log1p(dist)), ("same_type", same_t), ("same_batch", same_b)):
            rec[name] = float(np.corrcoef(x, y)[0, 1] ** 2) if x.std() > 0 and y.std() > 0 else 0.0
        out.append(rec)
    return out


@torch.no_grad()
def attention_by_layer(adapter, batch) -> dict[int, torch.Tensor]:
    ins = adapter.layer_inputs(batch)
    return {l: flow_attention_matrix(layer.self_attn, layer.norm1(ins[l]))
            for l, layer in enumerate(adapter.model.encoder.layers)}


@torch.no_grad()
def recon_loss(adapter, batch) -> float:
    out = adapter.predict_expression(batch)
    pred = out["values"].float()
    obs = batch.inputs["x_seq"].to_dense().to(pred.device).float()
    return float(((torch.log1p(pred) - torch.log1p(obs)) ** 2).mean())


@torch.no_grad()
def masking_test(adapter, batch, coords, cell_types, layer: int, k: int = 10, rng=None) -> dict:
    rng = rng or np.random.default_rng(0)
    N = len(coords)
    nb = knn_indices(coords, k)
    m_nb = torch.zeros(N, N, dtype=torch.bool)
    m_nb[np.repeat(np.arange(N), k), nb.ravel()] = True
    m_rand = torch.zeros(N, N, dtype=torch.bool)
    for c in range(N):
        same = np.flatnonzero((cell_types == cell_types[c]) & (np.arange(N) != c))
        pick = rng.choice(same, size=min(k, len(same)), replace=False) if len(same) else []
        m_rand[c, pick] = True
    base = recon_loss(adapter, batch)
    lyr = adapter.model.encoder.layers[layer]
    with masked_flow_attention(lyr, m_nb):
        l_nb = recon_loss(adapter, batch)
    with masked_flow_attention(lyr, m_rand):
        l_rand = recon_loss(adapter, batch)
    return {"base": base, "mask_neighbours": l_nb, "mask_random_same_type": l_rand,
            "uses_space": bool(l_nb - base > l_rand - base)}


def shuffled_null(coords, cell_types, rng, sections=None):
    return shuffle_coords_within_type(coords, cell_types, rng, sections)
