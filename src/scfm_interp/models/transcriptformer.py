"""TranscriptFormer adapter (CZI): TF-Sapiens and TF-Metazoa.

Faithful to ``transcriptformer.model.inference.run_inference`` and
``data.dataloader.process_batch``:
* gene tokens are frozen ESM2 protein embeddings; counts enter the attention as
  an expression-aware score bias ``log1p(count)`` on keys (causal in training,
  everywhere when ``embed=True``);
* the model is autoregressive over genes and **right-shifted**: the input at
  position j is gene j-1 (position 0 is [START]); the output at position j
  predicts gene j. This adapter aligns positions with their *input* gene, so
  ``gene_idx[:, j]`` is the gene whose token is fed at position j;
* gene order is the AnnData column order of expressed genes (``sort_genes`` and
  ``randomize_genes`` false in the released config), counts clipped at 30.

For TF-Metazoa (cross-species, H5) mouse genes are mapped to the shared human
GeneIndex via one-to-one orthologs (``ortholog_map``); the species-native id is
kept in ``meta['native_ids']``.

``order`` (optional, per cell) lets Experiment 3c place a TF before or after a
target to test causal order.
"""

from __future__ import annotations

import os

import numpy as np
import torch

from .base import TOK_GENE, TOK_OTHER, TOK_PAD, Batch, HookPoint, ModelAdapter, to_dense


class TranscriptFormerAdapter(ModelAdapter):
    name = "transcriptformer"

    def load(self) -> "TranscriptFormerAdapter":
        from omegaconf import OmegaConf  # type: ignore
        from transcriptformer.model.model import Transcriptformer  # type: ignore
        from transcriptformer.tokenizer.vocab import load_vocabs_and_embeddings  # type: ignore

        c = self.cfg
        ck = c["checkpoint_path"]
        cfg = OmegaConf.load(c["inference_config"])
        cfg = OmegaConf.merge(OmegaConf.load(os.path.join(ck, "config.json")), cfg)
        cfg.model.checkpoint_path = ck
        cfg.model.inference_config.load_checkpoint = os.path.join(ck, "model_weights.pt")
        cfg.model.data_config.aux_vocab_path = os.path.join(ck, "vocabs")
        cfg.model.data_config.esm2_mappings_path = os.path.join(ck, "vocabs")
        cfg.model.model_config.compile_block_mask = bool(c.get("compile_block_mask", False))
        self.tf_cfg = cfg
        (gene_vocab, aux_vocab), emb = load_vocabs_and_embeddings(cfg)
        model = Transcriptformer(data_config=cfg.model.data_config, model_config=cfg.model.model_config,
                                 loss_config=cfg.model.loss_config, inference_config=cfg.model.inference_config,
                                 gene_vocab_dict=gene_vocab, aux_vocab_dict=aux_vocab, emb_matrix=emb)
        sd = torch.load(cfg.model.inference_config.load_checkpoint, weights_only=True, map_location="cpu")
        model.load_state_dict(sd)
        self.model = model.to(self.device).eval()
        self.gene_vocab = gene_vocab
        self.pad_id = gene_vocab[cfg.model.data_config.pad_token]
        # shared-index id for every vocabulary token (via orthologs for non-human)
        orth = c.get("ortholog_map") or {}
        if not orth and c.get("ortholog_map_file") and os.path.exists(c["ortholog_map_file"]):
            import pandas as pd

            df = pd.read_csv(c["ortholog_map_file"], sep="\t")
            orth = dict(zip(df["mouse_ensembl"], df["human_ensembl"]))
        self.tok_to_gene = {}
        for gid, tok in gene_vocab.items():
            base = str(gid).split(".")[0]
            gi = self.genes.idx(orth.get(base, base))
            if gi >= 0:
                self.tok_to_gene[int(tok)] = gi
        self.gene_to_tok = {}
        for tok, gi in self.tok_to_gene.items():
            self.gene_to_tok.setdefault(gi, tok)
        self.max_len = int(cfg.model.model_config.seq_len)
        self.clip = float(cfg.model.data_config.clip_counts or 1e10)
        return self

    def hook_points(self):
        return [HookPoint(l, "output", "bld") for l in self.model.transformer_encoder.encoder_layers]

    def vocabulary(self):
        return np.array(sorted(self.gene_to_tok))

    def frozen_input_params(self):
        return [n for n, _ in self.model.named_parameters() if n.startswith("gene_embeddings")]

    @property
    def d_model(self) -> int:
        return int(self.tf_cfg.model.model_config.embed_dim)

    def tokenize(self, X, var_gene_idx, cell_ids, rng, obs=None, order: list[np.ndarray] | None = None) -> Batch:
        from transcriptformer.data.dataclasses import BatchData  # type: ignore

        meta = self._cache_meta(X, var_gene_idx, rng, obs)
        X = to_dense(X).astype(np.float32)
        var_gene_idx = np.asarray(var_gene_idx)
        B, L = X.shape[0], self.max_len
        toks = np.full((B, L), self.pad_id, np.int64)
        counts = np.zeros((B, L), np.float32)
        in_gene = np.full((B, L), -1, np.int64)
        col_tok = np.array([self.gene_to_tok.get(int(g), -1) if g >= 0 else -1 for g in var_gene_idx])
        for b in range(B):
            cols = np.flatnonzero((X[b] > 0) & (col_tok >= 0)) if order is None else np.asarray(order[b])
            cols = cols[:L]
            n = len(cols)
            toks[b, :n] = col_tok[cols]
            counts[b, :n] = np.clip(X[b, cols], 0, self.clip)
            in_gene[b, :n] = var_gene_idx[cols]
        # right shift: input position j carries gene j-1; position 0 is START
        gidx = np.full((B, L), -1, np.int64)
        gidx[:, 1:] = in_gene[:, :-1]
        special = np.where(gidx >= 0, TOK_GENE, TOK_PAD).astype(np.int8)
        special[:, 0] = TOK_OTHER
        bd = BatchData(gene_counts=torch.from_numpy(counts), gene_token_indices=torch.from_numpy(toks),
                       aux_token_indices=self._aux(obs, B))
        meta["target_gene_idx"] = in_gene  # gene predicted at each position
        return Batch({"batch": bd}, gidx, special == TOK_GENE, special, np.asarray(cell_ids), meta)

    def _aux(self, obs, B):
        cols = self.tf_cfg.model.data_config.get("aux_cols")
        if not cols:
            return None
        from transcriptformer.tokenizer.tokenizer import BatchObsTokenizer  # type: ignore

        aux_vocab = self.model.aux_vocab_dict if hasattr(self.model, "aux_vocab_dict") else None
        if obs is None or aux_vocab is None:
            return None
        try:
            tok = BatchObsTokenizer(aux_vocab)
            return tok({k: obs[k].to_numpy() for k in cols.split(",")})
        except Exception as exc:  # aux tokens are optional; never silently wrong
            raise RuntimeError(f"could not build TranscriptFormer aux tokens for {cols}: {exc}") from exc

    def _run(self, batch: Batch, embed: bool = True) -> dict:
        from transcriptformer.data.dataclasses import BatchData  # type: ignore

        bd = batch.inputs["batch"]
        bd = BatchData(gene_counts=bd.gene_counts.to(self.device),
                       gene_token_indices=bd.gene_token_indices.to(self.device),
                       aux_token_indices=None if bd.aux_token_indices is None else bd.aux_token_indices.to(self.device))
        return self.model(bd, embed=embed)

    @torch.no_grad()
    def cell_embedding(self, batch, patch=None):
        return self.forward(batch, patch=patch, return_outputs=True)["outputs"]["embeddings"]

    @torch.no_grad()
    def predict_expression(self, batch, patch=None) -> dict:
        """Count head: predicted rate ``mu`` for the gene at each position."""
        out = self.forward(batch, patch=patch, return_outputs=True)["outputs"]
        return {"gene_idx_per_pos": batch.meta["target_gene_idx"], "values": out["mu"]}
