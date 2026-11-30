"""Nicheformer adapter (Tejada-Lapuerta, Schaar et al., Nat. Methods 2025).

Faithful to ``nicheformer.data.dataset`` / ``models._nicheformer``:
* genes are ranked by expression *relative to the technology mean*: counts are
  size-factor normalised, divided by the per-technology mean vector
  (``technology_mean``; files shipped with the model), and the non-zero genes
  are sorted in decreasing order; gene token = vocabulary index + 30
  (``aux_tokens``); 20,310-gene vocabulary with each human-mouse ortholog pair
  mapped to one token;
* three context tokens are prepended in the order [specie, assay, modality]
  (``on_after_batch_transfer``), then truncated to ``context_length`` (1500);
* padding (0) is mapped to 1 and excluded with ``src_key_padding_mask``
  (``complete_masking`` with p = 0);
* the cell embedding (``get_embeddings``) is the mean over positions 3: of the
  last layer *including padding positions* - reproduced as upstream does it.

Context-token ids are read from the model config (``context_tokens``). They
come from Nicheformer's tutorials, not from code in the repository, so the
sanity check verifies them against the paper's embedding benchmark.
"""

from __future__ import annotations

import numpy as np
import torch

from .base import TOK_CONTEXT, TOK_GENE, TOK_PAD, Batch, HookPoint, ModelAdapter, to_dense

AUX = 30
PAD_IN, PAD = 0, 1


def sf_normalize(x: np.ndarray, target: float = 10_000.0) -> np.ndarray:
    s = x.sum(1, keepdims=True)
    s[s == 0] = 1
    return x / s * target


class NicheformerAdapter(ModelAdapter):
    name = "nicheformer"
    has_context_tokens = True

    def load(self) -> "NicheformerAdapter":
        from nicheformer.models import Nicheformer  # type: ignore
        import anndata as ad

        c = self.cfg
        model = Nicheformer.load_from_checkpoint(c["checkpoint"], strict=False, map_location="cpu")
        self.model = model.to(self.device).eval()
        ref = ad.read_h5ad(c["reference_h5ad"], backed="r")  # model.h5ad: var = model gene order
        self.vocab_gene_idx = self.genes.lookup(ref.var_names, "ensembl")
        self.tech_means = {k: np.load(v) for k, v in c["technology_means"].items()}
        self.ctx = c["context_tokens"]
        self.context_length = int(self.model.hparams.context_length)
        self.batch_first = bool(self.model.hparams.batch_first)
        return self

    def hook_points(self):
        layout = "bld" if self.batch_first else "lbd"
        return [HookPoint(l, "output", layout) for l in self.model.encoder.layers]

    def vocabulary(self):
        return np.unique(self.vocab_gene_idx[self.vocab_gene_idx >= 0])

    @property
    def d_model(self) -> int:
        return int(self.model.hparams.dim_model)

    def _context_ids(self, obs, B: int, defaults: dict) -> np.ndarray:
        out = np.zeros((B, 3), np.int64)
        for j, key in enumerate(("specie", "assay", "modality")):
            col = f"nf_{key}"
            if obs is not None and col in obs:
                out[:, j] = [self.ctx[key][str(v)] for v in obs[col]]
            else:
                out[:, j] = self.ctx[key][str(defaults[key])]
        return out

    def tokenize(self, X, var_gene_idx, cell_ids, rng, obs=None) -> Batch:
        meta = self._cache_meta(X, var_gene_idx, rng, obs)
        c = self.cfg
        X = to_dense(X).astype(np.float64)
        var_gene_idx = np.asarray(var_gene_idx)
        B, V = X.shape[0], len(self.vocab_gene_idx)
        col_of = {g: j for j, g in enumerate(var_gene_idx) if g >= 0}
        x = np.zeros((B, V))
        for v, g in enumerate(self.vocab_gene_idx):
            j = col_of.get(g)
            if j is not None:
                x[:, v] = X[:, j]
        defaults = c.get("default_context", {"specie": "human", "assay": "10x 3' v3", "modality": "dissociated"})
        tech = (obs["nf_technology_mean"].iloc[0] if obs is not None and "nf_technology_mean" in obs
                else c.get("default_technology_mean", "dissociated"))
        mean = self.tech_means[tech].astype(np.float64).copy()
        mean += mean == 0
        x = sf_normalize(np.nan_to_num(x)) / mean[None]
        L = self.context_length
        n_gene_slots = L - 3
        ids = np.full((B, L), PAD, np.int64)
        gidx = np.full((B, L), -1, np.int64)
        special = np.full((B, L), TOK_PAD, np.int8)
        ids[:, :3] = self._context_ids(obs, B, defaults)
        special[:, :3] = TOK_CONTEXT
        for b in range(B):
            nz = np.flatnonzero(x[b])
            order = nz[np.argsort(-x[b, nz], kind="stable")][:n_gene_slots]
            n = len(order)
            ids[b, 3:3 + n] = order + AUX
            gidx[b, 3:3 + n] = self.vocab_gene_idx[order]
            special[b, 3:3 + n] = TOK_GENE
        attn_mask = ids == PAD
        valid = (special == TOK_GENE) & (gidx >= 0)
        return Batch({"ids": torch.from_numpy(ids), "pad": torch.from_numpy(attn_mask)},
                     gidx, valid, special, np.asarray(cell_ids), meta)

    def _run(self, batch: Batch) -> dict:
        ids = batch.inputs["ids"].to(self.device)
        pad = batch.inputs["pad"].to(self.device)
        if not self.batch_first:
            raise NotImplementedError("checkpoint with batch_first=False: transpose inputs")
        return self.model(ids, pad)

    @torch.no_grad()
    def cell_embedding(self, batch, patch=None, exclude_padding: bool = False):
        last = self.n_layers - 1
        h = self.forward(batch, layers=[last], patch=patch)["acts"][last][:, 3:, :]
        if not exclude_padding:  # upstream get_embeddings behaviour
            return h.mean(1)
        keep = torch.from_numpy(batch.special[:, 3:] == TOK_GENE).to(h.device)
        return (h * keep[..., None]).sum(1) / keep.sum(1, keepdim=True).clamp_min(1)

    @torch.no_grad()
    def predict_expression(self, batch, patch=None) -> dict:
        """Masked-gene readout: mean predicted gene-token distribution over
        gene positions (which genes the model expects to be expressed)."""
        out = self.forward(batch, patch=patch, return_outputs=True)["outputs"]["mlm_prediction"]
        keep = torch.from_numpy(batch.special == TOK_GENE).to(out.device)
        p = torch.softmax(out, -1)
        p = (p * keep[..., None]).sum(1) / keep.sum(1, keepdim=True).clamp_min(1)
        gene_cols = p[:, AUX:AUX + len(self.vocab_gene_idx)]
        return {"gene_idx": self.vocab_gene_idx, "values": gene_cols}

    def swap_context(self, batch: Batch, **tokens) -> Batch:
        """Return a copy with context tokens replaced, e.g. modality='spatial'."""
        ids = batch.inputs["ids"].clone()
        for j, key in enumerate(("specie", "assay", "modality")):
            if key in tokens:
                ids[:, j] = self.ctx[key][str(tokens[key])]
        return Batch({"ids": ids, "pad": batch.inputs["pad"]}, batch.gene_idx, batch.valid,
                     batch.special, batch.cell_ids, batch.meta)
