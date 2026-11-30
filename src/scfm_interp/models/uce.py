"""UCE adapter (Rosen, Roohani et al.).

Faithful to ``UCE/evaluate.py::run_eval`` and ``UCE/eval_data.py``:

* genes are tokens whose input embedding is a frozen ESM2 protein embedding
  (5120-d), indexed through the per-species offset table;
* each cell sentence samples ``sample_size`` (1024) genes *with replacement*,
  weighted by log1p(counts); genes are grouped by chromosome (chromosome order
  shuffled), sorted by genomic start within a chromosome, and wrapped in
  chromosome open/close tokens, with CLS at position 0;
* the encoder is ``nn.TransformerEncoder`` with ``batch_first=False``, so hook
  outputs are sequence-first (layout ``lbd``);
* the cell embedding is the L2-normalised decoder output at the CLS position.

Two faithful-but-surprising details are reproduced deliberately:
1. upstream passes ``src_key_padding_mask=(1 - mask)`` as a *float* tensor,
   which PyTorch treats as an additive mask (+1 on padding logits) rather than
   excluding padding. We call ``model.forward`` exactly as upstream does.
2. ``nn.TransformerEncoder`` may convert inputs to nested tensors in eval mode,
   which would hand hooks a NestedTensor. We set ``enable_nested_tensor=False``;
   ``scfm sanity-check uce4`` verifies the CLS embedding is unchanged by this.

Because genes are sampled with replacement, a gene can occupy several
positions; downstream code averages over all positions of a gene.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .base import TOK_CLS, TOK_GENE, TOK_OTHER, TOK_PAD, Batch, HookPoint, ModelAdapter, to_dense


@contextlib.contextmanager
def _cwd(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class UCEAdapter(ModelAdapter):
    name = "uce"

    def load(self) -> "UCEAdapter":
        c = self.cfg
        repo = Path(c["repo_dir"])
        sys.path.insert(0, str(repo))
        with _cwd(repo):
            from model import TransformerModel  # type: ignore
            from evaluate import get_ESM2_embeddings  # type: ignore
            from data_proc.data_utils import get_species_to_pe, get_spec_chrom_csv  # type: ignore

            args = argparse.Namespace(token_file=c["token_file"], token_dim=c.get("token_dim", 5120))
            model = TransformerModel(token_dim=c.get("token_dim", 5120), d_model=1280, nhead=20,
                                     d_hid=c.get("d_hid", 5120), nlayers=c["nlayers"], dropout=0.05,
                                     output_dim=c.get("output_dim", 1280))
            empty_pe = torch.zeros(145469, 5120)
            model.pe_embedding = nn.Embedding.from_pretrained(empty_pe)
            model.load_state_dict(torch.load(c["model_loc"], map_location="cpu"), strict=True)
            all_pe = get_ESM2_embeddings(args)
            if all_pe.shape[0] != 145469:
                model.pe_embedding = nn.Embedding.from_pretrained(all_pe)
            # gene -> (protein-embedding row, chromosome code, start)
            species = c.get("species", "human")
            species_to_pe = get_species_to_pe(c["protein_embeddings_dir"])
            with open(c["offset_pkl_path"], "rb") as fh:
                offsets = pickle.load(fh)
            spec_pe_genes = list(species_to_pe[species].keys())
            offset = offsets[species]
            chrom = get_spec_chrom_csv(c["spec_chrom_csv_path"])
            chrom = chrom[chrom["species"] == species].set_index("gene_symbol")
        model.transformer_encoder.enable_nested_tensor = bool(c.get("enable_nested_tensor", False))
        self.model = model.to(self.device).eval()
        pe_pos = {g: i for i, g in enumerate(spec_pe_genes)}
        n = len(self.genes)
        self.pe_row = np.full(n, -1, np.int64)
        self.chrom_code = np.full(n, -1, np.int64)
        self.chrom_start = np.zeros(n, np.float64)
        codes = chrom["spec_chrom"].cat.codes
        for gi, sym in enumerate(self.genes.symbol):
            s = str(sym).upper()
            if s in pe_pos and s in chrom.index:
                row = chrom.loc[s]
                if isinstance(row, type(chrom)):  # duplicated symbol in table
                    row = row.iloc[0]
                    code = int(codes.loc[s].iloc[0])
                else:
                    code = int(codes.loc[s])
                self.pe_row[gi] = pe_pos[s] + offset
                self.chrom_code[gi] = code
                self.chrom_start[gi] = float(row["start"])
        return self

    # ------------------------------------------------------------------ meta
    def hook_points(self):
        return [HookPoint(l, "output", "lbd") for l in self.model.transformer_encoder.layers]

    def vocabulary(self):
        return np.flatnonzero(self.pe_row >= 0)

    def frozen_input_params(self):
        return ["pe_embedding.weight"]

    @property
    def d_model(self) -> int:
        return 1280

    # ------------------------------------------------------------ tokenise
    def tokenize(self, X, var_gene_idx, cell_ids, rng, obs=None) -> Batch:
        c = self.cfg
        pad_len, sample_size = c.get("pad_length", 1536), c.get("sample_size", 1024)
        PAD, CHR_R, CLS, OFF = 0, 2, 3, c.get("chrom_token_offset", 143574)
        meta = self._cache_meta(X, var_gene_idx, rng, obs)
        X = to_dense(X).astype(np.float64)
        var_gene_idx = np.asarray(var_gene_idx)
        keep = (var_gene_idx >= 0) & (self.pe_row[np.clip(var_gene_idx, 0, None)] >= 0)
        cols = np.flatnonzero(keep)
        g = var_gene_idx[cols]
        pe, chrom, start = self.pe_row[g], self.chrom_code[g], self.chrom_start[g]
        B = X.shape[0]
        sent = np.full((B, pad_len), PAD, np.int64)
        gidx = np.full((B, pad_len), -1, np.int64)
        special = np.full((B, pad_len), TOK_PAD, np.int8)
        mask = np.zeros((B, pad_len), np.float32)
        longest = 0
        for b in range(B):
            counts = X[b, cols]
            w = np.log1p(counts)
            if w.sum() <= 0:
                sent[b, 0], special[b, 0], mask[b, 0] = CLS, TOK_CLS, 1
                continue
            w = w / w.sum()
            choice = rng.choice(len(w), size=sample_size, p=w, replace=True)
            choice = choice[np.argsort(chrom[choice], kind="stable")]
            new_chrom, new_start = chrom[choice], start[choice]
            sent[b, 0], special[b, 0] = CLS, TOK_CLS
            i = 1
            uq = np.unique(new_chrom)
            rng.shuffle(uq)
            for ch in uq:
                sent[b, i], special[b, i] = int(ch) + OFF, TOK_OTHER
                i += 1
                loc = np.flatnonzero(new_chrom == ch)
                to_add = choice[loc[np.argsort(new_start[loc], kind="stable")]]
                sent[b, i:i + len(to_add)] = pe[to_add]
                gidx[b, i:i + len(to_add)] = g[to_add]
                special[b, i:i + len(to_add)] = TOK_GENE
                i += len(to_add)
                sent[b, i], special[b, i] = CHR_R, TOK_OTHER
                i += 1
            if c.get("shuffle_order", False):  # 3d artifact check: destroy chromosome grouping
                gp = np.flatnonzero(special[b, :i] == TOK_GENE)
                perm = rng.permutation(gp)
                sent[b, gp], gidx[b, gp] = sent[b, perm], gidx[b, perm]
            mask[b, :i] = 1
            longest = max(longest, i)
        longest = max(longest, 1)
        sl = slice(0, longest)
        inputs = {"sentences": torch.from_numpy(sent[:, sl]), "mask": torch.from_numpy(mask[:, sl])}
        return Batch(inputs, gidx[:, sl], special[:, sl] == TOK_GENE, special[:, sl], np.asarray(cell_ids), meta)

    # -------------------------------------------------------------- forward
    def _run(self, batch: Batch) -> dict:
        sent = batch.inputs["sentences"].to(self.device).permute(1, 0)
        mask = batch.inputs["mask"].to(self.device)
        src = self.model.pe_embedding(sent.long())
        src = nn.functional.normalize(src, dim=2)
        gene_output, embedding = self.model.forward(src, mask=mask)
        return {"gene_output": gene_output, "embedding": embedding}

    @torch.no_grad()
    def cell_embedding(self, batch, patch=None):
        return self.forward(batch, patch=patch, return_outputs=True)["outputs"]["embedding"]

    @torch.no_grad()
    def predict_expression(self, batch, patch=None, gene_idx: np.ndarray | None = None) -> dict:
        """UCE's binary decoder: P(gene expressed | cell embedding, protein embedding)."""
        emb = self.cell_embedding(batch, patch=patch)
        if gene_idx is None:
            gene_idx = np.unique(batch.meta["var_gene_idx"][batch.meta["var_gene_idx"] >= 0])
        gene_idx = np.asarray([g for g in gene_idx if self.pe_row[g] >= 0])
        pe = self.model.pe_embedding(torch.as_tensor(self.pe_row[gene_idx], device=self.device))
        B, G = emb.shape[0], len(gene_idx)
        ce = emb[:, None, :].expand(B, G, emb.shape[1]).reshape(B * G, -1)
        ge = pe[None].expand(B, G, pe.shape[1]).reshape(B * G, -1)
        logits = self.model.predict(ce, ge).reshape(B, G)
        return {"gene_idx": gene_idx, "values": torch.sigmoid(logits)}
