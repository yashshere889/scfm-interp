"""Geneformer V2-316M adapter (reference arm; same checkpoint as Kendiukhov).

Rank-value encoding as in ``geneformer.TranscriptomeTokenizer``: counts are
normalised to 10,000 per cell, divided by each gene's non-zero median
(``gene_median_dictionary``), ranked in decreasing order, truncated to
``model_input_size - 2`` and wrapped in <cls> ... <eos> (V2 dictionaries).
The model is a HuggingFace ``BertForMaskedLM``; hidden states after each layer
are the outputs of ``bert.encoder.layer[i]`` (tuple, first element).

Cell embedding follows Geneformer's ``EmbExtractor`` defaults as configured
(``emb_layer`` -1 = penultimate layer, ``emb_mode`` "cls" or "mean").
"""

from __future__ import annotations

import pickle

import numpy as np
import torch

from .base import TOK_CLS, TOK_GENE, TOK_OTHER, TOK_PAD, Batch, HookPoint, ModelAdapter, to_dense


class GeneformerAdapter(ModelAdapter):
    name = "geneformer"

    def load(self) -> "GeneformerAdapter":
        from transformers import BertForMaskedLM  # type: ignore

        c = self.cfg
        self.model = BertForMaskedLM.from_pretrained(c["model_dir"], attn_implementation="eager").to(self.device).eval()
        with open(c["token_dictionary"], "rb") as fh:
            self.token_dict = pickle.load(fh)
        with open(c["gene_median_dictionary"], "rb") as fh:
            self.medians = pickle.load(fh)
        self.max_len = int(c.get("model_input_size", 4096))
        n = len(self.genes)
        self.tok = np.full(n, -1, np.int64)
        self.med = np.ones(n)
        for i, e in enumerate(self.genes.ensembl):
            if e in self.token_dict and e in self.medians:
                self.tok[i] = self.token_dict[e]
                self.med[i] = self.medians[e]
        self.cls_id = self.token_dict.get("<cls>", 2)
        self.eos_id = self.token_dict.get("<eos>", 3)
        self.pad_id = self.token_dict.get("<pad>", 0)
        self.mask_id = self.token_dict.get("<mask>", 1)
        return self

    def hook_points(self):
        return [HookPoint(l, "output", "bld") for l in self.model.bert.encoder.layer]

    def vocabulary(self):
        return np.flatnonzero(self.tok >= 0)

    @property
    def d_model(self) -> int:
        return int(self.model.config.hidden_size)

    def tokenize(self, X, var_gene_idx, cell_ids, rng, obs=None) -> Batch:
        meta = self._cache_meta(X, var_gene_idx, rng, obs)
        X = to_dense(X).astype(np.float64)
        var_gene_idx = np.asarray(var_gene_idx)
        ok = (var_gene_idx >= 0) & (self.tok[np.clip(var_gene_idx, 0, None)] >= 0)
        B, L = X.shape[0], self.max_len
        ids = np.full((B, L), self.pad_id, np.int64)
        gidx = np.full((B, L), -1, np.int64)
        special = np.full((B, L), TOK_PAD, np.int8)
        n_counts = X.sum(1)
        for b in range(B):
            cols = np.flatnonzero((X[b] > 0) & ok)
            g = var_gene_idx[cols]
            score = X[b, cols] / max(n_counts[b], 1) * 10_000 / self.med[g]
            order = np.argsort(-score, kind="stable")[: L - 2]
            n = len(order)
            ids[b, 0], special[b, 0] = self.cls_id, TOK_CLS
            ids[b, 1:1 + n] = self.tok[g[order]]
            gidx[b, 1:1 + n] = g[order]
            special[b, 1:1 + n] = TOK_GENE
            ids[b, 1 + n], special[b, 1 + n] = self.eos_id, TOK_OTHER
        longest = int((special != TOK_PAD).sum(1).max()) if B else 1
        sl = slice(0, max(longest, 1))
        ids, gidx, special = ids[:, sl], gidx[:, sl], special[:, sl]
        attn = (special != TOK_PAD).astype(np.int64)
        return Batch({"input_ids": torch.from_numpy(ids), "attention_mask": torch.from_numpy(attn)},
                     gidx, special == TOK_GENE, special, np.asarray(cell_ids), meta)

    def _run(self, batch: Batch) -> dict:
        inp = {k: v.to(self.device) for k, v in batch.inputs.items()}
        out = self.model(**inp, output_hidden_states=False)
        return {"logits": out.logits}

    @torch.no_grad()
    def cell_embedding(self, batch, patch=None):
        c = self.cfg
        # Geneformer convention: emb_layer 0 = last layer, -1 = penultimate
        layer = self.n_layers - 1 + int(c.get("emb_layer", -1))
        layer = max(0, min(self.n_layers - 1, layer))
        h = self.forward(batch, layers=[layer], patch=patch)["acts"][layer]
        if c.get("emb_mode", "mean") == "cls":
            return h[:, 0]
        keep = torch.from_numpy(batch.special == TOK_GENE).to(h.device)
        return (h * keep[..., None]).sum(1) / keep.sum(1, keepdim=True).clamp_min(1)
