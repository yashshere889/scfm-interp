"""Adapter mechanics: tokenisation alignment, hook capture/patching, layouts.

The toy model always runs. Upstream-code tests (UCE, scBERT, CellPLM) build
small randomly initialised models from the *real* upstream source when
SCFM_UPSTREAM_REFS points at a directory with the cloned repositories (as in
this project's dev setup); otherwise they are skipped.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from scfm_interp.data.genes import GeneIndex
from scfm_interp.models.base import TOK_GENE
from scfm_interp.models.toy import ToyAdapter, ToyGeneformer

REFS = os.environ.get("SCFM_UPSTREAM_REFS")


def toy(n_genes=50, max_len=40):
    torch.manual_seed(0)
    genes = GeneIndex.synthetic(n_genes)
    m = ToyGeneformer(n_genes, d_model=32, n_layers=3, n_heads=4, max_len=max_len)
    return ToyAdapter({"max_len": max_len}, genes, "cpu", model=m).load(), genes


def counts(B=6, G=50, seed=0):
    rng = np.random.default_rng(seed)
    return rng.poisson(rng.gamma(0.5, 2, size=(B, G))).astype(float)


def test_toy_tokenisation_alignment():
    ad, genes = toy()
    X = counts()
    b = ad.tokenize(X, np.arange(50), np.arange(6), np.random.default_rng(0))
    for i in range(6):
        pos = np.flatnonzero(b.valid[i])
        g = b.gene_idx[i, pos]
        assert set(g) == set(np.flatnonzero(X[i] > 0))  # every expressed gene, once
        assert np.all(np.diff(X[i, g]) <= 0)             # rank order (medians are 1)
        assert np.all(b.inputs["ids"][i, pos].numpy() == g + 3)


def test_hooks_capture_and_patch():
    ad, _ = toy()
    b = ad.tokenize(counts(), np.arange(50), np.arange(6), np.random.default_rng(0))
    out = ad.forward(b, layers=[0, 2], return_outputs=True)
    assert out["acts"][2].shape == (6, 41, 32)
    # identity patch leaves outputs unchanged
    same = ad.forward(b, patch={1: lambda h: h}, return_outputs=True)["outputs"]["logits"]
    assert torch.allclose(same, out["outputs"]["logits"], atol=1e-6)
    # zero patch changes downstream layers but captured patched layer is zero
    res = ad.forward(b, layers=[1, 2], patch={1: torch.zeros_like}, return_outputs=True)
    assert torch.count_nonzero(res["acts"][1]) == 0
    assert not torch.allclose(res["acts"][2], out["acts"][2])


def test_drop_genes_and_twin():
    ad, _ = toy()
    X = counts()
    b = ad.tokenize(X, np.arange(50), np.arange(6), np.random.default_rng(0))
    top = int(np.argmax(X.sum(0)))
    b2 = ad.drop_genes(b, [top])
    assert top not in set(b2.gene_idx[b2.valid].tolist())
    twin = ad.random_twin(seed=1)
    e1, e2 = ad.cell_embedding(b), twin.cell_embedding(b)
    assert not torch.allclose(e1, e2) and twin.random_init and not ad.random_init


def test_sample_positions_and_stream():
    from scfm_interp.activations import stream_activations

    ad, _ = toy()
    X = counts(B=20)
    src = [(X[i:i + 5], np.arange(50), np.arange(i, i + 5), None) for i in range(0, 20, 5)]
    chunks = list(stream_activations(ad, src, layer=1, n_per_cell=4, rng=np.random.default_rng(0)))
    n = sum(len(c) for c in chunks)
    assert 0 < n <= 80 and chunks[0].dtype == np.float16 and chunks[0].shape[1] == 32


@pytest.mark.skipif(not REFS, reason="SCFM_UPSTREAM_REFS not set")
def test_uce_layout_and_masking_against_upstream():
    sys.path.insert(0, str(Path(REFS) / "UCE"))
    from model import TransformerModel
    from scfm_interp.models.uce import UCEAdapter

    torch.manual_seed(0)
    G = 30
    genes = GeneIndex.synthetic(G)
    m = TransformerModel(token_dim=16, d_model=1280, nhead=20, d_hid=64, nlayers=2, output_dim=1280, dropout=0.0)
    m.pe_embedding = torch.nn.Embedding.from_pretrained(torch.randn(200, 16))
    m.transformer_encoder.enable_nested_tensor = False
    ad = UCEAdapter({"pad_length": 64, "sample_size": 40, "chrom_token_offset": 150}, genes, "cpu")
    ad.model = m.eval()
    ad.pe_row = np.arange(G) + 10
    ad.chrom_code = np.arange(G) % 3
    ad.chrom_start = np.arange(G, dtype=float)
    X = counts(B=3, G=G)
    b = ad.tokenize(X, np.arange(G), np.arange(3), np.random.default_rng(0))
    # sentence structure: CLS, then chromosome blocks of genes sorted by start
    s = b.inputs["sentences"][0].numpy()
    assert s[0] == 3 and set(b.gene_idx[0][b.valid[0]]) <= set(np.flatnonzero(X[0] > 0))
    out = ad.forward(b, layers=[1], return_outputs=True)
    # manual recompute exactly as upstream run_eval
    src = torch.nn.functional.normalize(m.pe_embedding(b.inputs["sentences"].permute(1, 0).long()), dim=2)
    x = m.pos_encoder(m.encoder(src) * np.sqrt(1280))
    ref = m.transformer_encoder(x, src_key_padding_mask=(1 - b.inputs["mask"]))
    assert torch.allclose(out["acts"][1], ref.transpose(0, 1), atol=1e-4)
    # nested-tensor setting does not change the CLS embedding
    m.transformer_encoder.enable_nested_tensor = True
    e_nested = ad._run(b)["embedding"]
    assert torch.allclose(e_nested, out["outputs"]["embedding"], atol=1e-4)


@pytest.mark.skipif(not REFS, reason="SCFM_UPSTREAM_REFS not set")
def test_scbert_prehooks_capture_residual_stream():
    sys.path.insert(0, str(Path(REFS) / "scBERT"))
    # same shim the scBERT container applies: torch.qr was removed from PyTorch;
    # the projection matrix is a checkpoint buffer, so this does not change results
    if not hasattr(torch, "_scfm_qr_patched"):
        torch.qr = lambda A, some=True: torch.linalg.qr(A, mode="reduced" if some else "complete")
        torch._scfm_qr_patched = True
    from performer_pytorch import PerformerLM
    from scfm_interp.models.scbert import ScBERTAdapter

    torch.manual_seed(0)
    m = PerformerLM(num_tokens=7, dim=32, depth=3, max_seq_len=21, heads=4, local_attn_heads=0,
                    g2v_position_emb=False).eval()
    ad = ScBERTAdapter({}, GeneIndex.synthetic(20), "cpu")
    ad.model, ad.n_class, ad.panel_gene_idx = m, 7, np.arange(20)
    ids = torch.randint(0, 6, (2, 21))
    from scfm_interp.models.base import Batch

    b = Batch({"ids": ids}, np.zeros((2, 21), int), np.ones((2, 21), bool), np.zeros((2, 21), np.int8), np.arange(2))
    acts = ad.forward(b, layers=[0, 1, 2])["acts"]
    # reference: run the Performer manually, adding residuals as SequentialSequence does
    x = m.token_emb(ids)
    x = x + m.pos_emb(x)
    x = m.dropout(x)
    layer_pos_emb = m.layer_pos_emb(x)
    resid = []
    for f, g in m.performer.net.layers:
        x = x + f(x, pos_emb=layer_pos_emb)
        x = x + g(x)
        resid.append(x)
    for i in range(3):
        assert torch.allclose(acts[i], resid[i], atol=1e-5), i
    # tokenisation: log2(1+cp10k) floored, clipped at 5, trailing token appended
    X = np.zeros((1, 20)); X[0, 0] = 1000; X[0, 1] = 9000
    bt = ad.tokenize(X, np.arange(20), np.arange(1), np.random.default_rng(0))
    assert bt.inputs["ids"].shape == (1, 21) and bt.inputs["ids"][0, 0] == 5 and bt.inputs["ids"][0, 2] == 0


@pytest.mark.skipif(not REFS, reason="SCFM_UPSTREAM_REFS not set")
def test_cellplm_flow_attention_reconstruction():
    sys.path.insert(0, str(Path(REFS) / "CellPLM"))
    from CellPLM.layer.flowformer import Flow_Attention, FlowformerLayer
    from scfm_interp.models.cellplm import flow_attention_matrix, flow_attention_output, masked_flow_attention

    torch.manual_seed(0)
    attn = Flow_Attention(32, 4).eval()
    x = torch.randn(25, 32)
    ref = attn(x.unsqueeze(0))[0]
    W = flow_attention_matrix(attn, x)
    assert W.shape == (4, 25, 25)
    assert torch.allclose(flow_attention_output(attn, x, W), ref, atol=1e-5)
    layer = FlowformerLayer(32, 4, dropout=0.0).eval()
    h = torch.randn(25, 32)
    base = layer(h)
    none = torch.zeros(25, 25, dtype=torch.bool)
    with masked_flow_attention(layer, none):
        assert torch.allclose(layer(h), base, atol=1e-5)
    mask = torch.zeros(25, 25, dtype=torch.bool); mask[:, :10] = True
    with masked_flow_attention(layer, mask):
        assert not torch.allclose(layer(h), base, atol=1e-4)
    assert torch.allclose(layer(h), base)  # restored
