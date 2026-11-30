"""Gene-level feature readouts scored by the target-specificity test.

A readout maps a batch of cells (raw counts) and a list of genes to an array
(cells, genes, features) of feature activations *at each gene's token
positions* (mean over positions when a gene occupies several, e.g. UCE's
sampling with replacement), NaN where the gene has no token in that cell.

* :class:`SAEReadout`      model residual stream at one layer -> SAE features
* :class:`DecoderReadout`  a model's own gene-level output (CellPLM, which has no
                           gene tokens: the decoder's predicted expression of
                           each gene, a single "feature")
* :class:`BaselineReadout` co-expression dictionary / LDVAE baselines

``drop_genes`` removes genes from the *input* (TF-own-token control): the
counts are zeroed before tokenisation, so the model never sees the TF.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from ...models.base import ModelAdapter
from ...sae.model import SparseAutoencoder


def _zero_cols(X, var_gene_idx, drop) -> np.ndarray:
    X = np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=np.float64)
    if len(drop):
        X = X.copy()
        X[:, np.isin(var_gene_idx, np.asarray(drop))] = 0
    return X


class SAEReadout:
    def __init__(self, adapter: ModelAdapter, layer: int, sae: SparseAutoencoder, name: str | None = None):
        self.adapter, self.layer, self.sae = adapter, layer, sae
        self.name = name or f"{getattr(adapter, 'config_name', adapter.name)}_L{layer}"
        self.n_features = sae.cfg.n_features
        self.sae_device = next(sae.parameters()).device

    @torch.no_grad()
    def gene_features(self, X, var_gene_idx, cell_ids, obs, genes: Sequence[int], rng,
                      drop_genes: Sequence[int] = ()) -> torch.Tensor:
        X = _zero_cols(X, var_gene_idx, drop_genes)
        batch = self.adapter.tokenize(X, var_gene_idx, cell_ids, rng, obs=obs)
        h = self.adapter.forward(batch, layers=[self.layer])["acts"][self.layer]
        B, G, F = batch.n_cells, len(genes), self.n_features
        out = torch.full((B, G, F), float("nan"), device=self.sae_device)
        gpos = {int(g): k for k, g in enumerate(genes)}
        gi = batch.gene_idx
        sel = batch.valid & np.isin(gi, np.asarray(genes))
        rows, cols = np.nonzero(sel)
        if len(rows) == 0:
            return out
        acts = h[torch.from_numpy(rows).to(h.device), torch.from_numpy(cols).to(h.device)]
        f = self.sae.encode(acts.to(self.sae_device).float())
        k = torch.as_tensor([gpos[int(g)] for g in gi[rows, cols]], device=self.sae_device)
        r = torch.as_tensor(rows, device=self.sae_device)
        flat = r * G + k
        sums = torch.zeros(B * G, F, device=self.sae_device).index_add_(0, flat, f)
        cnt = torch.zeros(B * G, device=self.sae_device).index_add_(0, flat, torch.ones_like(flat, dtype=torch.float))
        have = cnt > 0
        out.view(B * G, F)[have] = sums[have] / cnt[have, None]
        return out


class DecoderReadout:
    """Single-feature readout: the model's predicted expression of each gene."""

    def __init__(self, adapter: ModelAdapter, name: str | None = None):
        self.adapter = adapter
        self.name = name or f"{getattr(adapter, 'config_name', adapter.name)}_decoder"
        self.n_features = 1

    @torch.no_grad()
    def gene_features(self, X, var_gene_idx, cell_ids, obs, genes, rng, drop_genes=()) -> torch.Tensor:
        X = _zero_cols(X, var_gene_idx, drop_genes)
        batch = self.adapter.tokenize(X, var_gene_idx, cell_ids, rng, obs=obs)
        pe = self.adapter.predict_expression(batch)
        vals = pe["values"].float()
        out = torch.full((batch.n_cells, len(genes), 1), float("nan"), device=vals.device)
        if "gene_idx" in pe:
            col = {int(g): j for j, g in enumerate(np.asarray(pe["gene_idx"]))}
            for k, g in enumerate(genes):
                j = col.get(int(g))
                if j is not None:
                    out[:, k, 0] = vals[:, j]
        else:  # per-position predictions (gene_idx_per_pos)
            gpp = np.asarray(pe["gene_idx_per_pos"])
            for k, g in enumerate(genes):
                m = torch.from_numpy(gpp == g).to(vals.device)
                c = m.sum(1)
                s = (vals * m).sum(1)
                out[c > 0, k, 0] = s[c > 0] / c[c > 0]
        return out


class BaselineReadout:
    def __init__(self, model, name: str):
        self.model, self.name = model, name
        self.n_features = model.n_features

    def gene_features(self, X, var_gene_idx, cell_ids, obs, genes, rng, drop_genes=()) -> torch.Tensor:
        X = _zero_cols(X, var_gene_idx, drop_genes)
        return torch.from_numpy(self.model.gene_features(X, var_gene_idx, genes))
