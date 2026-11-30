"""scBERT adapter (Yang et al., Nat. Mach. Intell. 2022).

Faithful to ``scBERT/preprocess.py`` + ``predict.py``:
* the input is the full 16,906-gene PanglaoDB panel (fixed order, the order of
  gene2vec rows) plus one trailing token: 16,907 positions;
* values are normalize_total(1e4) -> log2(1 + x) -> floor -> clip to 5
  (``CLASS - 2`` with bin_num = 5); token ids are those bins (MASK = PAD = 6);
* positions carry gene2vec embeddings (``Gene2VecPositionalEmbedding``), frozen;
* the encoder is a Performer (linear attention, 6 layers, 10 heads, dim 200).

Hooking: Performer's ``SequentialSequence`` adds residuals inline
(``x = x + f(x); x = x + g(x)``) so no module outputs the residual stream.
The residual after layer i is the *input* of layer i+1's attention wrapper; after
the last layer it is the input of the final LayerNorm. Hooks are forward
pre-hooks there.

Upstream's ``output_attentions`` path is buggy (it calls ``f`` a second time on
the already-updated ``x``), so attention is rebuilt from the random-feature maps
in :mod:`scfm_interp.experiments.exp3_probes.scbert_probe` instead.

Sampling note: every panel gene is a token, including unexpressed ones (bin 0).
By default activation sampling only draws from expressed genes
(``sample_expressed_only``), matching the other gene-token models whose inputs
are expressed genes; this is configurable.
"""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

import numpy as np
import torch

from .base import TOK_GENE, TOK_OTHER, Batch, HookPoint, ModelAdapter, to_dense


class ScBERTAdapter(ModelAdapter):
    name = "scbert"

    def load(self) -> "ScBERTAdapter":
        c = self.cfg
        sys.path.insert(0, str(Path(c["repo_dir"])))
        from performer_pytorch import PerformerLM  # type: ignore

        self.bin_num = int(c.get("bin_num", 5))
        self.n_class = self.bin_num + 2
        panel = [l.strip() for l in open(c["gene_panel"]) if l.strip()]
        self.panel_gene_idx = self.genes.lookup(panel, "symbol")
        seq_len = len(panel) + 1
        old = os.getcwd()
        os.chdir(c["gene2vec_cwd"])  # Gene2VecPositionalEmbedding loads '../data/gene2vec_16906.npy'
        try:
            model = PerformerLM(num_tokens=self.n_class, dim=200, depth=6, max_seq_len=seq_len,
                                heads=10, local_attn_heads=0, g2v_position_emb=True)
        finally:
            os.chdir(old)
        ck = torch.load(c["checkpoint"], map_location="cpu")
        model.load_state_dict(ck["model_state_dict"])
        self.model = model.to(self.device).eval()
        self.seq_len = seq_len
        return self

    def hook_points(self):
        layers = self.model.performer.net.layers
        hps = [HookPoint(layers[i + 1][0], "input", "bld") for i in range(len(layers) - 1)]
        hps.append(HookPoint(self.model.norm, "input", "bld"))
        return hps

    def vocabulary(self):
        return np.unique(self.panel_gene_idx[self.panel_gene_idx >= 0])

    def frozen_input_params(self):
        return ["pos_emb.emb.weight"]

    @property
    def d_model(self) -> int:
        return 200

    def tokenize(self, X, var_gene_idx, cell_ids, rng, obs=None) -> Batch:
        meta = self._cache_meta(X, var_gene_idx, rng, obs)
        X = to_dense(X).astype(np.float64)
        var_gene_idx = np.asarray(var_gene_idx)
        B, P = X.shape[0], len(self.panel_gene_idx)
        col_of = {g: j for j, g in enumerate(var_gene_idx) if g >= 0}
        counts = np.zeros((B, P))
        for p, g in enumerate(self.panel_gene_idx):
            j = col_of.get(g)
            if j is not None:
                counts[:, p] = X[:, j]
        tot = X.sum(1, keepdims=True)  # normalise over all measured genes, as scanpy does
        tot[tot == 0] = 1
        val = np.log2(1 + counts / tot * 1e4)
        tok = np.clip(np.floor(val), 0, self.n_class - 2).astype(np.int64)
        ids = np.concatenate([tok, np.zeros((B, 1), np.int64)], 1)
        gidx = np.concatenate([np.broadcast_to(self.panel_gene_idx, (B, P)), np.full((B, 1), -1)], 1).copy()
        special = np.full(ids.shape, TOK_GENE, np.int8)
        special[:, -1] = TOK_OTHER
        special[gidx < 0] = TOK_OTHER
        valid = special == TOK_GENE
        if self.cfg.get("sample_expressed_only", True):
            valid &= np.concatenate([counts > 0, np.zeros((B, 1), bool)], 1)
        meta["bins"] = ids
        return Batch({"ids": torch.from_numpy(ids)}, gidx, valid, special, np.asarray(cell_ids), meta)

    def _run(self, batch: Batch) -> dict:
        ids = batch.inputs["ids"].to(self.device)
        logits = self.model(ids)
        return {"logits": logits}

    @torch.no_grad()
    def cell_embedding(self, batch, patch=None):
        """Mean of final-layer token states over all panel positions.

        scBERT's paper uses a fine-tuned classifier head, not a pooled
        embedding; for the shared pipeline we use the pooled final residual
        (the input to the conv/classifier head in fine-tuning)."""
        last = self.n_layers - 1
        h = self.forward(batch, layers=[last], patch=patch)["acts"][last]
        return h[:, :-1].mean(1)

    @torch.no_grad()
    def predict_expression(self, batch, patch=None) -> dict:
        """Masked-bin readout: expected expression bin per panel gene."""
        out = self.forward(batch, patch=patch, return_outputs=True)["outputs"]["logits"]
        p = torch.softmax(out[:, :-1, : self.n_class - 1], -1)
        bins = torch.arange(self.n_class - 1, device=p.device, dtype=p.dtype)
        return {"gene_idx": self.panel_gene_idx, "values": (p * bins).sum(-1)}

    def mask_positions(self, batch: Batch, positions: np.ndarray) -> Batch:
        """Replace the bins at ``positions`` (B, L bool) by the MASK token."""
        ids = batch.inputs["ids"].clone()
        ids[torch.from_numpy(positions)] = self.n_class - 1
        return Batch({"ids": ids}, batch.gene_idx, batch.valid, batch.special, batch.cell_ids, batch.meta)
