"""CellPLM adapter (Wen, Tang et al., ICLR 2024).

CellPLM treats *cells as tokens and tissues as sentences*: a cell's token is the
expression-weighted sum of learned gene embeddings (``OmicsEmbedder``: sparse
log1p(counts) @ gene_emb), optionally concatenated with a spatial positional
encoding of its coordinates, and the encoder attends across all cells of a
batch (one tissue section / sample per forward pass).

Consequences for this study:
* the residual stream is cell-level: hook layout ``nd`` -> canonical (N, 1, d);
  ``token_level = False``. There are no per-gene positions, so Experiment 2
  uses the decoder's predicted expression for each target gene instead.
* cell-cell attention: the released checkpoint's encoder type is read from its
  config (``enc_mod``); for Flowformer (linear "flow" attention) the effective
  cell-cell mixing matrix is reconstructed explicitly by
  :func:`flow_attention_matrix` (exact for flow attention: out_i = sum_j W_ij v_j),
  and :func:`masked_flow_attention` implements the plan's attention-masking
  causal test.

Inputs follow ``CellPLM.utils.data.TranscriptomicDataset``: ``x_seq`` sparse
counts, ``coord`` (N, 2) from obs ``x_FOV_px``/``y_FOV_px`` (or -1 when
dissociated), ``batch`` ids. The decoder variant is loaded with the imputation
pipeline's overrides so that ``recon``/``mean`` (gene-level predicted
expression) is available; ``latent`` is the cell embedding.
"""

from __future__ import annotations

import numpy as np
import torch

from .base import TOK_GENE, Batch, HookPoint, ModelAdapter, to_dense


class CellPLMAdapter(ModelAdapter):
    name = "cellplm"
    token_level = False

    def load(self) -> "CellPLMAdapter":
        from CellPLM.pipeline import load_pretrain  # type: ignore
        from CellPLM.pipeline.imputation import ImputationDefaultModelConfig  # type: ignore

        c = self.cfg
        overwrite = dict(ImputationDefaultModelConfig)
        overwrite.update(c.get("overwrite_config", {}))
        model = load_pretrain(c["pretrain_prefix"], overwrite, c["ckpt_dir"])
        self.model = model.to(self.device).eval()
        gl = list(model.embedder.feat_enc.pretrained_gene_list)
        self.model_genes = gl
        self.model_gene_idx = self.genes.lookup(gl, "ensembl")
        self.enc_mod = type(model.encoder.layers[0]).__name__
        return self

    def hook_points(self):
        return [HookPoint(l, "output", "nd") for l in self.model.encoder.layers]

    def vocabulary(self):
        return np.unique(self.model_gene_idx[self.model_gene_idx >= 0])

    @property
    def d_model(self) -> int:
        return int(self.model.encoder.layers[0].norm1.normalized_shape[0])

    def tokenize(self, X, var_gene_idx, cell_ids, rng, obs=None) -> Batch:
        meta = self._cache_meta(X, var_gene_idx, rng, obs)
        X = to_dense(X).astype(np.float32)
        var_gene_idx = np.asarray(var_gene_idx)
        in_model = np.isin(var_gene_idx, self.model_gene_idx[self.model_gene_idx >= 0]) & (var_gene_idx >= 0)
        cols = np.flatnonzero(in_model)
        # de-duplicate columns mapping to the same gene
        _, first = np.unique(var_gene_idx[cols], return_index=True)
        cols = cols[np.sort(first)]
        e_ids = self.genes.to_ensembl(var_gene_idx[cols])
        xs = torch.from_numpy(X[:, cols]).to_sparse()
        N = X.shape[0]
        if obs is not None and {"x_FOV_px", "y_FOV_px"} <= set(obs.columns) and not self.cfg.get("ignore_coords", False):
            coord = torch.tensor(np.stack([obs["x_FOV_px"].to_numpy(), obs["y_FOV_px"].to_numpy()], 1), dtype=torch.float32)
        else:
            coord = torch.zeros(N, 2) - 1
        batch_ids = torch.zeros(N, dtype=torch.long)
        meta.update({"gene_list": e_ids, "cols": cols, "col_gene_idx": var_gene_idx[cols]})
        inputs = {"x_seq": xs, "coord": coord, "batch": batch_ids}
        gidx = np.full((N, 1), -1, np.int64)
        return Batch(inputs, gidx, np.ones((N, 1), bool), np.full((N, 1), TOK_GENE, np.int8),
                     np.asarray(cell_ids), meta)

    def _run(self, batch: Batch) -> dict:
        from CellPLM.utils.data import XDict  # type: ignore

        d = {k: v.to(self.device) for k, v in batch.inputs.items()}
        out, _ = self.model(XDict(d), batch.meta["gene_list"])
        return out

    @torch.no_grad()
    def cell_embedding(self, batch, patch=None):
        return self.forward(batch, patch=patch, return_outputs=True)["outputs"]["latent"]

    @torch.no_grad()
    def predict_expression(self, batch, patch=None) -> dict:
        out = self.forward(batch, patch=patch, return_outputs=True)["outputs"]
        vals = out.get("mean", out.get("recon"))
        return {"gene_idx": batch.meta["col_gene_idx"], "values": vals}

    def layer_inputs(self, batch: Batch) -> dict[int, torch.Tensor]:
        """Residual stream *entering* each encoder layer, (N, d)."""
        store, handles = {}, []
        for i, layer in enumerate(self.model.encoder.layers):
            handles.append(layer.register_forward_pre_hook(
                lambda m, a, i=i: store.__setitem__(i, a[0].detach())))
        try:
            with torch.no_grad():
                self._run(batch)
        finally:
            for h in handles:
                h.remove()
        return store


# --------------------------------------------------------------------- attention
@torch.no_grad()
def flow_attention_matrix(attn, x: torch.Tensor) -> torch.Tensor:
    """Effective (heads, N, N) mixing matrix of CellPLM's ``Flow_Attention``.

    Flow attention computes, per head,
        out_i = sink_alloc_i * sum_j [ (q_i * sink_in_i) . k_j ] * (v_j * src_comp_j)
    so the weight cell j receives from cell i is
        W_ij = sink_alloc_i * sink_in_i * (q_i . k_j) * src_comp_j,
    applied to v_j. ``x`` is the *normalised* layer input (norm1(h)), (N, d).
    The reconstruction is checked against the module's own output in tests.
    """
    xb = x.unsqueeze(0)
    B, L, _ = xb.shape
    H = attn.n_heads
    q = attn.query_projection(xb).view(B, L, H, -1).transpose(1, 2)
    k = attn.key_projection(xb).view(B, L, H, -1).transpose(1, 2)
    q, k = attn.kernel_method(q), attn.kernel_method(k)
    eps = attn.eps
    sink_in = 1.0 / torch.einsum("nhld,nhd->nhl", q + eps, k.sum(2) + eps)
    src_out = 1.0 / torch.einsum("nhld,nhd->nhl", k + eps, q.sum(2) + eps)
    cons_sink = torch.einsum("nhld,nhd->nhl", q + eps, (k * src_out[..., None]).sum(2) + eps)
    cons_src = torch.einsum("nhld,nhd->nhl", k + eps, (q * sink_in[..., None]).sum(2) + eps)
    cons_src = torch.clamp(cons_src, -1.0, 1.0)
    sink_alloc = torch.sigmoid(cons_sink * (float(q.shape[2]) / float(k.shape[2])))
    src_comp = torch.softmax(cons_src, dim=-1) * float(k.shape[2])
    qk = torch.einsum("nhld,nhmd->nhlm", q * sink_in[..., None], k)
    W = qk * src_comp[:, :, None, :] * sink_alloc[..., None]
    return W[0]


def flow_attention_output(attn, x: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """Recompute the attention output from an explicit (possibly edited) W."""
    xb = x.unsqueeze(0)
    B, L, _ = xb.shape
    H = attn.n_heads
    v = attn.value_projection(xb).view(B, L, H, -1).transpose(1, 2)[0]  # (H, N, dh)
    out = torch.einsum("hlm,hmd->hld", W, v).transpose(0, 1).reshape(L, -1)
    return attn.dropout(attn.out_projection(out))


class masked_flow_attention:
    """Context manager: zero W_ij for masked (i, j) pairs in one CellPLM layer.

    ``pair_mask`` is a bool (N, N) tensor, True where attention is removed.
    Normalisers are kept at their unmasked values, so the intervention removes
    exactly the masked pairs' contributions (documented in docs/METHODS_NOTES.md).
    """

    def __init__(self, layer, pair_mask: torch.Tensor):
        self.layer, self.mask = layer, pair_mask

    def __enter__(self):
        layer, mask = self.layer, self.mask
        attn = layer.self_attn
        self._orig = layer._sa_block

        def _sa_block(x):
            W = flow_attention_matrix(attn, x)
            W = W.masked_fill(mask[None].to(W.device), 0.0)
            return layer.dropout1(flow_attention_output(attn, x, W))

        layer._sa_block = _sa_block
        return self

    def __exit__(self, *exc):
        self.layer._sa_block = self._orig
        return False
