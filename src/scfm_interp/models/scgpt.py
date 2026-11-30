"""scGPT whole-human adapter (reference arm; same checkpoint as Kendiukhov).

Faithful to ``scgpt.tasks.cell_emb``: non-zero genes of each cell with a <cls>
token (value = pad_value) prepended, per-cell binning into ``n_bins`` and
random down-sampling to ``max_length`` (``DataCollator(do_binning=True,
sampling=True, keep_first_n_tokens=1)``); cell embedding = L2-normalised <cls>
state from ``model._encode``.

The model is built with ``use_fast_transformer=False``: scGPT's
``load_pretrained`` renames flash-attn ``Wqkv`` parameters to
``nn.MultiheadAttention.in_proj_*``, so the checkpoint loads into the standard
``nn.TransformerEncoder`` and no flash-attn v1 build is needed on Barkla.
Nested-tensor conversion is disabled so hooks see dense tensors.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .base import TOK_CLS, TOK_GENE, TOK_PAD, Batch, HookPoint, ModelAdapter, to_dense


class ScGPTAdapter(ModelAdapter):
    name = "scgpt"

    def load(self) -> "ScGPTAdapter":
        from scgpt.model import TransformerModel  # type: ignore
        from scgpt.tokenizer import GeneVocab  # type: ignore
        from scgpt.utils import load_pretrained  # type: ignore

        d = Path(self.cfg["model_dir"])
        vocab = GeneVocab.from_file(d / "vocab.json")
        for s in ["<pad>", "<cls>", "<eoc>"]:
            if s not in vocab:
                vocab.append_token(s)
        vocab.set_default_index(vocab["<pad>"])
        mc = json.loads((d / "args.json").read_text())
        model = TransformerModel(ntoken=len(vocab), d_model=mc["embsize"], nhead=mc["nheads"], d_hid=mc["d_hid"],
                                 nlayers=mc["nlayers"], nlayers_cls=mc["n_layers_cls"], n_cls=1, vocab=vocab,
                                 dropout=mc["dropout"], pad_token=mc["pad_token"], pad_value=mc["pad_value"],
                                 do_mvc=True, do_dab=False, use_batch_labels=False, domain_spec_batchnorm=False,
                                 explicit_zero_prob=False, use_fast_transformer=False,
                                 fast_transformer_backend="flash", pre_norm=False)
        load_pretrained(model, torch.load(d / "best_model.pt", map_location="cpu"), verbose=False)
        model.transformer_encoder.enable_nested_tensor = False
        self.model = model.to(self.device).eval()
        self.vocab, self.mc = vocab, mc
        self.pad_id, self.cls_id = vocab[mc["pad_token"]], vocab["<cls>"]
        itos = vocab.get_itos()
        self.tok_to_gene = np.array([self.genes.idx_symbol(s) for s in itos])
        self.gene_to_tok = {}
        for t, g in enumerate(self.tok_to_gene):
            if g >= 0:
                self.gene_to_tok.setdefault(int(g), t)
        return self

    def hook_points(self):
        return [HookPoint(l, "output", "bld") for l in self.model.transformer_encoder.layers]

    def vocabulary(self):
        return np.array(sorted(self.gene_to_tok))

    @property
    def d_model(self) -> int:
        return int(self.mc["embsize"])

    def tokenize(self, X, var_gene_idx, cell_ids, rng, obs=None) -> Batch:
        from scgpt.data_collator import DataCollator  # type: ignore

        meta = self._cache_meta(X, var_gene_idx, rng, obs)
        X = to_dense(X).astype(np.float32)
        var_gene_idx = np.asarray(var_gene_idx)
        col_tok = np.array([self.gene_to_tok.get(int(g), -1) if g >= 0 else -1 for g in var_gene_idx])
        coll = DataCollator(do_padding=True, pad_token_id=self.pad_id, pad_value=self.mc["pad_value"], do_mlm=False,
                            do_binning=True, max_length=int(self.cfg.get("max_length", 1200)), sampling=True,
                            keep_first_n_tokens=1)
        torch.manual_seed(meta["rng_seed"])  # DataCollator samples with torch RNG
        examples = []
        for b in range(X.shape[0]):
            nz = np.flatnonzero((X[b] > 0) & (col_tok >= 0))
            genes = np.insert(col_tok[nz], 0, self.cls_id)
            vals = np.insert(X[b, nz], 0, self.mc["pad_value"])
            examples.append({"id": b, "genes": torch.from_numpy(genes).long(), "expressions": torch.from_numpy(vals).float()})
        dd = coll(examples)
        gene = dd["gene"].numpy()
        gidx = np.where(gene >= 0, self.tok_to_gene[np.clip(gene, 0, None)], -1)
        special = np.full(gene.shape, TOK_GENE, np.int8)
        special[gene == self.pad_id] = TOK_PAD
        special[gene == self.cls_id] = TOK_CLS
        gidx[special != TOK_GENE] = -1
        return Batch({"gene": dd["gene"], "expr": dd["expr"]}, gidx, special == TOK_GENE, special,
                     np.asarray(cell_ids), meta)

    def _run(self, batch: Batch) -> dict:
        g = batch.inputs["gene"].to(self.device)
        e = batch.inputs["expr"].to(self.device)
        pad = g.eq(self.pad_id)
        h = self.model._encode(g, e, src_key_padding_mask=pad, batch_labels=None)
        return {"hidden": h}

    @torch.no_grad()
    def cell_embedding(self, batch, patch=None):
        h = self.forward(batch, patch=patch, return_outputs=True)["outputs"]["hidden"][:, 0, :]
        return torch.nn.functional.normalize(h, dim=1)

    @torch.no_grad()
    def predict_expression(self, batch, patch=None) -> dict:
        """Per-token expression prediction from the GEP decoder (``mlm_output``)."""
        g = batch.inputs["gene"].to(self.device)
        e = batch.inputs["expr"].to(self.device)
        store: dict = {}
        with self._hooks([], patch, store):
            out = self.model(g, e, src_key_padding_mask=g.eq(self.pad_id), CLS=False, MVC=False)
        return {"gene_idx_per_pos": batch.gene_idx, "values": out["mlm_output"]}
