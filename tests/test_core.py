import numpy as np
import pandas as pd
import pytest

from scfm_interp.config import load_config, config_hash
from scfm_interp.paths import get_paths, check_budget, StorageBudgetExceeded, tier_of
from scfm_interp.stats import (wilson_interval, benjamini_hochberg, label_permutation_test,
                               match_genes, bootstrap_diff, hypergeom_enrichment,
                               matched_null_enrichment)
from scfm_interp.stats.matching import balance_table
from scfm_interp.utils.shards import ShardWriter, ShardReader
from scfm_interp.utils.checkpoint import Checkpointer


def test_wilson_matches_plan_numbers():
    p, lo, hi = wilson_interval(6, 100)
    assert abs(p - 0.06) < 1e-12
    assert 0.025 < lo < 0.03 and 0.12 < hi < 0.13  # plan: "about 3-12%"
    p, lo, hi = wilson_interval(3, 48)  # published reference 6.2%
    assert lo < 0.0625 < hi


def test_bh_known_example():
    p = np.array([0.01, 0.04, 0.03, 0.005, np.nan])
    rej, q = benjamini_hochberg(p, 0.05)
    assert rej.tolist() == [True, True, True, True, False]
    assert np.isnan(q[-1])


def test_permutation_detects_shift_and_calibrated():
    rng = np.random.default_rng(1)
    n, f = 200, 50
    E = rng.normal(size=(n, f))
    lab = np.zeros(n, bool)
    lab[:40] = True
    E[lab, 0] += 1.5  # only feature 0 is target-specific
    res = label_permutation_test(E, lab, n_perm=2000, rng=rng)
    assert res["pvalue"][0] < 0.001
    null_p = res["pvalue"][1:]
    assert 0.3 < null_p.mean() < 0.7  # roughly uniform under null
    rej, _ = benjamini_hochberg(res["pvalue"])
    assert rej[0] and rej[1:].sum() <= 2


def test_matching_balances_covariates():
    rng = np.random.default_rng(0)
    genes = [f"g{i}" for i in range(2000)]
    cov = pd.DataFrame({"expr": rng.lognormal(size=2000), "degree": rng.poisson(5, 2000)}, index=genes)
    # targets are biased to high expression
    targets = list(cov.sort_values("expr").index[-100:])
    cand = [g for g in genes if g not in targets]
    m = match_genes(targets, cand, cov, k=1, rng=rng)
    assert len(m["matches"]) == 100 and len(set(m["matches"])) == 100
    bal = balance_table(targets, m["matches"], cov)
    assert abs(bal.loc["degree", "smd"]) < 0.3


def test_bootstrap_diff():
    a = np.r_[np.ones(30), np.zeros(70)]
    b = np.r_[np.ones(5), np.zeros(95)]
    r = bootstrap_diff(a, b, n_boot=2000)
    assert r["excludes_zero"] and r["estimate"] == pytest.approx(0.25)


def test_enrichment():
    universe = [f"g{i}" for i in range(1000)]
    sets = {"A": set(universe[:50]), "B": set(universe[500:560])}
    top = universe[:20] + universe[900:905]
    df = hypergeom_enrichment(top, sets, universe)
    assert df.set_index("set").loc["A", "p_hypergeom"] < 1e-10
    strata = pd.Series(["s"] * 1000, index=universe)
    mn = matched_null_enrichment(top, sets, strata, n_null=200)
    assert mn.set_index("set").loc["A", "p_matched"] < 0.01


def test_paths_and_budget(tmp_cfg, tmp_path):
    p = get_paths(tmp_cfg)
    assert p.sae == tmp_path / "scratch" / "sae"
    assert p.containers == tmp_path / "fastscratch" / "containers"
    assert tier_of(p, p.activation_cache) == "scratch"
    tmp_cfg["storage_budget_gb"]["scratch"] = 1e-6
    with pytest.raises(StorageBudgetExceeded):
        check_budget(p, p.activation_cache, 10_000)
    assert not p.is_writable_tier(p.tier("data") / "x")


def test_shards_roundtrip_and_resume(tmp_path):
    w = ShardWriter(tmp_path / "c", d_model=8, shard_tokens=100, max_tokens=250)
    for i in range(4):
        x = np.full((90, 8), i, np.float32)
        w.add(x, {"cell": np.arange(90), "gene": np.arange(90) + i, "pos": np.arange(90)})
    w.close()
    r = ShardReader(tmp_path / "c")
    assert r.n_tokens == 250 and r.complete
    x, m = r.load_all(with_meta=True)
    assert x.shape == (250, 8) and x.dtype == np.float16 and m.shape == (250, 3)
    n = sum(len(b) for b in r.iter_batches(64))
    assert n == 250


def test_checkpointer(tmp_path):
    ck = Checkpointer(tmp_path / "ck.pt", every_minutes=0, install_signals=False)
    assert ck.load() is None and ck.due()
    ck.save({"step": 3})
    assert ck.load()["step"] == 3 and not ck.is_final()
    ck.save({"step": 4}, final=True)
    assert ck.is_final()


def test_config_hash_stable():
    cfg = load_config()
    assert config_hash(cfg) == config_hash(dict(cfg))
