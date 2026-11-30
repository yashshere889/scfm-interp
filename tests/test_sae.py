import json

import numpy as np
import pandas as pd
import pytest
import torch

from scfm_interp.sae import (SAEConfig, SparseAutoencoder, MultiSAETrainer, ShuffleBuffer,
                             sweep_configs, group_configs, reconstruction_metrics, select_sae,
                             freeze_selection, assert_frozen)
from scfm_interp.sae.match import max_cosine, seed_stability
from scfm_interp.sae.select import SelectionNotFrozen


def synthetic(n=60_000, d=32, f=64, k=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    D = torch.nn.functional.normalize(torch.randn(f, d, generator=g), dim=1)
    idx = torch.stack([torch.randperm(f, generator=g)[:k] for _ in range(n)])
    coef = torch.rand(n, k, generator=g) * 2 + 0.5
    H = torch.zeros(n, f).scatter_(1, idx, coef)
    return H @ D + 3.0, D  # offset to exercise mean normalisation


def batches(x, bs):
    for s in range(0, len(x), bs):
        yield x[s:s + bs]


@pytest.mark.parametrize("kind", ["topk", "batchtopk"])
def test_sae_recovers_dictionary(tmp_path, kind):
    torch.manual_seed(0)
    x, D = synthetic()
    cfg = SAEConfig(d_model=32, expansion=4, k=3, kind=kind, lr=3e-3, dead_tokens=20_000)
    tr = MultiSAETrainer([cfg], tmp_path, total_tokens=3 * len(x), batch_size=512, log_every=10_000)
    tr.train((xb for _ in range(3) for xb in batches(x, 512)))
    sae = tr.saes[cfg.name].eval()
    m = reconstruction_metrics(sae, x[:5000])
    assert m["variance_explained"] > 0.85, m
    rec = max_cosine(D, sae.W_dec.detach().cpu())
    assert (rec > 0.9).float().mean() > 0.8, rec
    assert (tmp_path / cfg.name / "sae.pt").exists()
    sae2 = SparseAutoencoder.load(tmp_path / cfg.name / "sae.pt")
    assert torch.allclose(sae2(x[:10])[0], sae(x[:10])[0], atol=1e-5)


def test_decoder_rows_unit_norm_and_bio_sae_export(tmp_path):
    cfg = SAEConfig(d_model=16, expansion=2, k=4)
    sae = SparseAutoencoder(cfg)
    x = torch.randn(256, 16) * 5 + 2
    sae.fit_normalisation(x)
    assert torch.allclose(sae.W_dec.norm(dim=1), torch.ones(32), atol=1e-5)
    sae.export_bio_sae(tmp_path / "b.pt")
    st = torch.load(tmp_path / "b.pt", weights_only=False)
    W = st["model_state_dict"]
    # bio-sae encode: TopK(ReLU) of (x - mean) @ W_enc.T + b
    z_bio = (x - sae.mu) @ W["W_enc.weight"].T + W["W_enc.bias"]
    z_ours = sae.pre_acts(sae.normalise(x))
    assert torch.allclose(z_bio, z_ours, atol=1e-4)
    h = sae.encode(x)
    rec_bio = h @ W["W_dec.weight"].T + W["W_dec.bias"] + sae.mu
    assert torch.allclose(rec_bio, sae.decode(h), atol=1e-4)


def test_trainer_resume(tmp_path):
    x, _ = synthetic(n=8192)
    cfgs = [SAEConfig(d_model=32, expansion=2, k=4, seed=s) for s in range(2)]
    tr = MultiSAETrainer(cfgs, tmp_path, total_tokens=4096, batch_size=256, checkpoint_minutes=0)
    tr.train(batches(x, 256))
    assert tr.done()
    tr2 = MultiSAETrainer(cfgs, tmp_path, total_tokens=8192, batch_size=256)
    assert tr2.resume() and tr2.tokens == 4096
    tr2.train(batches(x[4096:], 256))
    assert tr2.tokens == 8192


def test_shuffle_buffer_yields_everything():
    src = (np.full((100, 4), i, np.float32) for i in range(10))
    out = torch.cat(list(ShuffleBuffer(src, capacity=300, batch_size=64, d_model=4)))
    assert len(out) == 1000
    vals, counts = out[:, 0].unique(return_counts=True)
    assert counts.tolist() == [100] * 10


def test_sweep_and_grouping():
    cfgs = sweep_configs(1280)
    assert len(cfgs) == 54
    groups = group_configs(cfgs, max_params=4e9)
    assert sum(len(g) for g in groups) == 54 and len(groups) >= 2


def test_selection_and_freeze(tmp_path):
    rows = []
    for e in (4, 8, 16):
        for k in (16, 32, 64):
            for s in range(3):
                rows.append(dict(name=f"topk_x{e}_k{k}_s{s}", kind="topk", expansion=e, k=k, seed=s,
                                 n_features=e * 100, l0=k, ers=1 - 1 / (k * e) + 0.001 * s,
                                 variance_explained=0.8, dead_fraction=0.05, probe_retention=0.97))
    df = pd.DataFrame(rows)
    sel = select_sae(df)
    assert sel["kind"] == "topk" and sel["seed"] == 1
    prereg = {"rule": "x"}
    freeze_selection(sel, df, tmp_path / "sel.json", prereg)
    assert assert_frozen(tmp_path / "sel.json", prereg)["selection"]["chosen"] == sel["chosen"]
    with pytest.raises(SelectionNotFrozen):
        assert_frozen(tmp_path / "sel.json", {"rule": "changed"})
    with pytest.raises(FileExistsError):
        freeze_selection(sel, df, tmp_path / "sel.json", prereg)


def test_seed_stability():
    D = torch.randn(50, 8)
    s = seed_stability([D, D + 0.01 * torch.randn(50, 8), torch.randn(50, 8)])
    assert 0.2 < s["mean_pairwise"] < 0.8


def test_freeze_refused_with_pending_decisions(tmp_path):
    from scfm_interp.sae.select import PendingDecisions

    df = pd.DataFrame([dict(name="a", kind="topk", expansion=4, k=16, seed=0, n_features=10, l0=16, ers=0.9,
                            variance_explained=0.8, dead_fraction=0.0, probe_retention=1.0)])
    with pytest.raises(PendingDecisions):
        freeze_selection(select_sae(df), df, tmp_path / "s.json", {"pending_decisions": ["x"]})
