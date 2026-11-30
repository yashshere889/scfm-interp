import numpy as np
import pandas as pd
import pytest
import torch

from scfm_interp.config import CONFIG_DIR, load_yaml
from scfm_interp.experiments.exp2_crispri.specificity import tf_target_specificity
from scfm_interp.experiments.exp2_crispri.run import hit_rate, beats_baseline, h3_test, h2_decision


def prereg(n_perm=500, n_perm_max=20_000):
    p = load_yaml(CONFIG_DIR / "prereg.yaml")
    p["experiment2"]["permutation"].update(n_perm=n_perm, n_perm_max=n_perm_max)
    p["experiment2"]["min_cells_per_gene"] = 5
    return p


class FakeReadout:
    """Feature values at gene g in cell c: noise; in 'perturbed' cells (flag in X
    column 0), feature 0 shifts at target genes; optionally feature 1 shifts at
    targets only while the TF column (last) is present (TF-self-driven)."""

    name = "fake"

    def __init__(self, targets, F=200, effect=1.5, self_driven=False, tf_col=None):
        self.targets, self.n_features, self.effect = set(targets), F, effect
        self.self_driven, self.tf_col = self_driven, tf_col

    def gene_features(self, X, var_gene_idx, cell_ids, obs, genes, rng, drop_genes=()):
        B = len(X)
        out = torch.from_numpy(rng.normal(size=(B, len(genes), self.n_features))).float()
        pert = torch.from_numpy(X[:, 0] > 0)
        tf_present = torch.from_numpy(X[:, self.tf_col] > 0) if self.tf_col is not None else torch.ones(B, dtype=torch.bool)
        if self.tf_col is not None and self.tf_col in list(drop_genes):
            tf_present[:] = False
        for k, g in enumerate(genes):
            if g in self.targets:
                out[pert, k, 0] += self.effect
                if self.self_driven:
                    out[pert & tf_present, k, 1] += self.effect
        return out


def make_inputs(n=60, G=100, seed=0):
    rng = np.random.default_rng(seed)
    Xp = np.ones((n, G)); Xc = np.ones((n, G)); Xc[:, 0] = 0
    return Xp, Xc, np.arange(G), list(range(10, 25)), list(range(40, 70))


def test_specificity_detects_planted_feature_and_excludes_self_driven():
    Xp, Xc, var, T, N = make_inputs()
    r = FakeReadout(T, self_driven=True, tf_col=99)
    res = tf_target_specificity(r, Xp, Xc, var, T, N, tf_gene=99, prereg=prereg(), rng=np.random.default_rng(0),
                                device="cpu", target_logfc={g: 1.0 for g in T})
    assert res["hit"] and 0 in res["features"]
    assert 1 not in res["features"] and res["n_self_driven"] >= 1   # TF-own-token feature excluded
    assert res["direction"]["n"] > 0
    assert res["max_perms"] > 500                                    # adaptive refinement kicked in


def test_specificity_null_has_no_hits():
    Xp, Xc, var, T, N = make_inputs(seed=1)
    hits = 0
    for s in range(5):
        r = FakeReadout(T, effect=0.0)
        res = tf_target_specificity(r, Xp, Xc, var, T, N, tf_gene=None, prereg=prereg(), rng=np.random.default_rng(s),
                                    device="cpu", seed=s)
        hits += res["hit"]
    assert hits <= 1


def test_summaries():
    a = pd.DataFrame({"tf": list("abcdefghij"), "status": "ok", "hit": [True] * 6 + [False] * 4})
    b = pd.DataFrame({"tf": list("abcdefghij"), "status": "ok", "hit": [False] * 10})
    hr = hit_rate(a)
    assert hr["hits"] == 6 and hr["lower"] < 0.6 < hr["upper"]
    assert beats_baseline(a, b, n_boot=2000)["beats"]
    h3 = h3_test({"uce33_L1": a, "scbert_L2": b}, {"protein": ["uce33"], "count_rank": ["scbert"]}, n_boot=2000)
    assert h3["gap_pp"] == pytest.approx(60) and not h3["rejected"]
    d = h2_decision({"uce33": hit_rate(a), "geneformer": hit_rate(b)}, ["geneformer"])
    assert d["rejected"] and d["models_exceeding"] == ["uce33"]


def test_exp1_feature_tables_and_classes():
    from scfm_interp.sae import SAEConfig, SparseAutoencoder
    from scfm_interp.experiments.exp1_atlas import features as F

    rng = np.random.default_rng(0)
    n, d = 4000, 16
    meta = np.stack([rng.integers(0, 200, n), rng.integers(0, 50, n), rng.integers(0, 100, n)], 1)
    acts = rng.normal(size=(n, d)).astype(np.float16)
    ct = pd.Series(np.where(np.arange(200) < 100, "B", "T"), index=np.arange(200))
    acts[np.isin(meta[:, 0], np.arange(100))] += 3.0   # a B-cell direction
    sae = SparseAutoencoder(SAEConfig(d_model=d, expansion=2, k=4)).eval()
    sae.fit_normalisation(torch.from_numpy(acts.astype(np.float32)))
    T = F.feature_tables(sae, acts, meta, [f"G{i}" for i in range(50)])
    au = F.cell_type_auroc(T.cell_profile, ct)
    lab = F.classify_features(sae.cfg.n_features, au, pd.DataFrame(), pd.DataFrame(),
                              pd.DataFrame({"position": T.token_pos_rho}))
    assert set(lab["primary"]) <= set(F.CLASSES)
    shares = F.class_shares_with_ci([lab, lab])
    assert abs(shares["share"].sum() - 1) < 1e-9


def test_universality_concepts():
    from scfm_interp.experiments.exp1_atlas.universality import pairwise_matches, concepts

    rng = np.random.default_rng(0)
    base = rng.normal(size=(500, 3))
    profiles = {m: np.c_[base + 0.1 * rng.normal(size=base.shape), rng.normal(size=(500, 5))] for m in "abcde"}
    mt = pairwise_matches(profiles, threshold=0.8)
    c = concepts(mt, min_models=4)
    assert len(c) == 3


def test_steering_clamp_moves_toward_feature():
    from scfm_interp.sae import SAEConfig, SparseAutoencoder
    from scfm_interp.experiments.exp1_atlas.steering import clamp_patch

    sae = SparseAutoencoder(SAEConfig(d_model=8, expansion=2, k=2)).eval()
    h = torch.randn(2, 5, 8)
    valid = torch.ones(2, 5, dtype=torch.bool)
    out = clamp_patch(sae, 3, 5.0, valid)(h)
    after = sae.encode(out.reshape(-1, 8))[:, 3]
    assert (after > sae.encode(h.reshape(-1, 8))[:, 3]).all()


def test_rsa():
    from scfm_interp.experiments.exp3_probes.rsa import rsa, cosine_matrix

    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 10))
    r = rsa(X, cosine_matrix(X), n_boot=20)
    assert r["rsa"] > 0.99


def test_gate1_tiny_end_to_end(tmp_path):
    from scfm_interp.experiments.exp4_controls.gate1 import run_gate1

    p = prereg(n_perm=200, n_perm_max=2000)
    cfg = dict(seed=0, n_genes=120, n_masters=15, n_regulators=30, n_knockdowns=4, n_control=150, n_per_kd=40,
               n_train=600, d_model=32, n_layers=2, n_heads=2, max_len=120, epochs=1, batch_size=64, layer=1,
               sae_expansion=2, sae_k=8, sae_tokens=20_000, tokens_per_cell=10, device="cpu", buffer=5000,
               sae_batch=256, dead_tokens=20_000)
    rep = run_gate1(p, tmp_path, cfg)
    assert set(rep["verdict"]) >= {"positive_control_pass", "negative_control_pass", "gate1_pass"}
    assert rep["grn"]["coexpr_nmf"]["n"] > 0 and (tmp_path / "gate1.json").exists()
