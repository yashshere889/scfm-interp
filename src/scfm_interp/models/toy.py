"""Small Geneformer-style transformer for the Gate 1 positive/negative controls.

Rank-value encoding (Geneformer): counts are normalised to 10k per cell,
expressed genes are divided by their non-zero median across the training corpus, sorted in decreasing order and
truncated to ``max_len``; a CLS token is prepended. The model is a 6-layer
pre-norm BERT encoder trained with masked-gene prediction. It is deliberately
the same kind of model as the reference arms so that "the test can detect
regulation when it is present" transfers to them.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..data.genes import GeneIndex
from .base import TOK_CLS, TOK_GENE, TOK_PAD, Batch, HookPoint, ModelAdapter, to_dense

PAD, CLS, MASK, N_SPECIAL = 0, 1, 2, 3


class ToyGeneformer(nn.Module):
    def __init__(self, n_genes: int, d_model: int = 128, n_layers: int = 6, n_heads: int = 4,
                 max_len: int = 512, dropout: float = 0.0):
        super().__init__()
        self.tok = nn.Embedding(n_genes + N_SPECIAL, d_model, padding_idx=PAD)
        self.pos = nn.Embedding(max_len + 1, d_model)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True,
                                       norm_first=True, activation="gelu")
            for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_genes + N_SPECIAL)

    def forward(self, ids: torch.Tensor) -> dict:
        pad = ids == PAD
        h = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))[None]
        for layer in self.layers:
            h = layer(h, src_key_padding_mask=pad)
        h = self.norm(h)
        return {"hidden": h, "logits": self.head(h), "pad": pad}


class ToyAdapter(ModelAdapter):
    name = "toy"

    def __init__(self, cfg: dict, genes: GeneIndex, device: str | None = None,
                 model: ToyGeneformer | None = None, medians: np.ndarray | None = None):
        super().__init__(cfg, genes, device)
        self.model = model
        self.medians = medians if medians is not None else np.ones(len(genes))
        self.max_len = int(cfg.get("max_len", 512))

    def load(self) -> "ToyAdapter":
        if self.model is None:
            ck = torch.load(self.cfg["checkpoint"], map_location="cpu", weights_only=False)
            self.model = ToyGeneformer(**ck["arch"])
            self.model.load_state_dict(ck["state_dict"])
            self.medians = np.asarray(ck["medians"])
        self.model.to(self.device).eval()
        return self

    def hook_points(self) -> list[HookPoint]:
        return [HookPoint(l, "output", "bld") for l in self.model.layers]

    def vocabulary(self) -> np.ndarray:
        return np.arange(len(self.genes))

    def tokenize(self, X, var_gene_idx, cell_ids, rng, obs=None) -> Batch:
        X = to_dense(X).astype(np.float64)
        var_gene_idx = np.asarray(var_gene_idx)
        L = self.max_len + 1
        B = X.shape[0]
        ids = np.full((B, L), PAD, np.int64)
        gidx = np.full((B, L), -1, np.int64)
        special = np.full((B, L), TOK_PAD, np.int8)
        ids[:, 0] = CLS
        special[:, 0] = TOK_CLS
        med = self.medians[var_gene_idx]
        tot = X.sum(1)
        for b in range(B):
            nz = np.flatnonzero(X[b] > 0)
            if len(nz) == 0:
                continue
            # Geneformer: normalise to 10k per cell, divide by non-zero median, rank
            score = X[b, nz] / max(tot[b], 1.0) * 1e4 / np.where(med[nz] > 0, med[nz], 1.0)
            order = nz[np.argsort(-score, kind="stable")][: self.max_len]
            n = len(order)
            ids[b, 1:1 + n] = var_gene_idx[order] + N_SPECIAL
            gidx[b, 1:1 + n] = var_gene_idx[order]
            special[b, 1:1 + n] = TOK_GENE
        meta = self._cache_meta(X, var_gene_idx, rng, obs)
        return Batch({"ids": torch.from_numpy(ids)}, gidx, special == TOK_GENE, special,
                     np.asarray(cell_ids), meta)

    def _run(self, batch: Batch) -> dict:
        return self.model(batch.inputs["ids"].to(self.device))

    @torch.no_grad()
    def cell_embedding(self, batch, patch=None):
        out = self.forward(batch, layers=[self.n_layers - 1], patch=patch)["acts"][self.n_layers - 1]
        valid = torch.from_numpy(batch.valid).to(out.device)
        return (out * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)

    @property
    def d_model(self) -> int:
        return self.model.tok.embedding_dim
