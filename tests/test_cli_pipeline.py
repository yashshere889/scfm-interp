"""The Barkla stage sequence, end to end on a fake layout (toy model, synthetic Census)."""

import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def fake_barkla(tmp_path, monkeypatch):
    for tier in ("scratch", "fastscratch", "data", "localscratch"):
        monkeypatch.setenv(f"SCFM_PATHS_{tier.upper()}", str(tmp_path / tier))
    small = {"SCFM_ACTIVATIONS_TOKENS_PER_CELL": "10", "SCFM_ACTIVATIONS_SAE_TRAINING_TOKENS": "20000",
             "SCFM_ACTIVATIONS_ANALYSIS_CACHE_TOKENS": "8000", "SCFM_ACTIVATIONS_SHARD_TOKENS": "3000",
             "SCFM_ACTIVATIONS_BUFFER_TOKENS": "4000", "SCFM_ACTIVATIONS_PROBE_CELLS": "400",
             "SCFM_SAE_EXPANSIONS": "[2]", "SCFM_SAE_KS": "[4, 8]", "SCFM_SAE_KINDS": "[topk]",
             "SCFM_SAE_SEEDS": "[0, 1]", "SCFM_SAE_BATCH_SIZE": "512", "SCFM_SAE_DEAD_TOKENS": "10000",
             "SCFM_SAE_GROUP_MAX_PARAMS": "1e9"}
    for k, v in small.items():
        monkeypatch.setenv(k, v)
    from scfm_interp.data.genes import GeneIndex
    from scfm_interp.experiments.exp4_controls.toy_train import train_toy

    G, rng = 60, np.random.default_rng(0)
    genes = GeneIndex.synthetic(G)
    raw = tmp_path / "scratch" / "raw" / "census_sample"
    raw.mkdir(parents=True)
    genes.save(raw / "gene_index.tsv")
    prog = rng.gamma(1, 1, size=(3, G))
    for part in range(2):
        ct = rng.integers(0, 3, 300)
        X = rng.poisson(prog[ct] * 2).astype(np.float32)
        obs = pd.DataFrame({"soma_joinid": np.arange(300) + 300 * part, "cell_type": [f"T{c}" for c in ct],
                            "assay": "10x", "dataset_id": "d0", "holdout": rng.random(300) < 0.3})
        obs.index = pd.Index(obs.soma_joinid.astype(str).to_numpy())
        a = ad.AnnData(X, obs=obs)
        a.var_names = genes.ensembl
        a.write_h5ad(raw / f"part_{part:05d}.h5ad")
    ann = tmp_path / "scratch" / "raw" / "annotations"
    ann.mkdir(parents=True)
    (ann / "c5.go.v2024.1.Hs.symbols.gmt").write_text(
        "\n".join(f"SET{i}\tx\t" + "\t".join(f"G{j}" for j in range(i * 10, i * 10 + 10)) for i in range(5)) + "\n")
    X0 = ad.read_h5ad(raw / "part_00000.h5ad").X
    train_toy(np.asarray(X0), tmp_path / "toy.pt", d_model=16, n_layers=2, n_heads=2, max_len=60, epochs=1,
              device="cpu")
    mdir = tmp_path / "models"
    mdir.mkdir()
    (mdir / "toytest.yaml").write_text(f"adapter: toy\ncheckpoint: {tmp_path / 'toy.pt'}\nmax_len: 60\n"
                                       f"batch_size: 50\nd_model: 16\nlayers: all\n")
    monkeypatch.setenv("SCFM_EXTRA_MODEL_CONFIGS", str(mdir))
    import yaml
    from scfm_interp.config import CONFIG_DIR

    pr = yaml.safe_load(open(CONFIG_DIR / "prereg.yaml"))
    pr["pending_decisions"] = []  # mechanics test: pretend decisions are resolved
    (tmp_path / "prereg.yaml").write_text(yaml.safe_dump(pr))
    monkeypatch.setenv("SCFM_PREREG", str(tmp_path / "prereg.yaml"))
    return tmp_path


def test_stage_sequence(fake_barkla, capsys):
    from scfm_interp.cli import main

    root = fake_barkla
    main(["probe-layers", "toytest"])
    assert json.loads((root / "scratch/results/layers/toytest.json").read_text())["best"] in (0, 1)
    main(["extract", "toytest"])
    man = json.loads((root / "scratch/activations/toytest/layer_1/manifest.json").read_text())
    assert man["complete"] and man["n_tokens"] > 1000
    assert (root / "scratch/activations/toytest/cells.csv").exists()
    main(["sae-groups", "toytest"])
    n_groups = int(capsys.readouterr().out.strip().splitlines()[-1])
    for g in range(n_groups):
        main(["sae-train", "toytest", "--layer", "1", "--group", str(g)])
    main(["sae-eval", "toytest", "--layer", "1"])
    m = pd.read_csv(root / "scratch/sae/toytest/layer_1/metrics.csv")
    assert len(m) == 4 and m["ers"].notna().all()
    m["probe_retention"] = 1.0  # tiny toy: make the quality gate irrelevant for this mechanics test
    m.to_csv(root / "scratch/sae/toytest/layer_1/metrics.csv", index=False)
    main(["sae-select", "toytest", "--layer", "1", "--freeze"])
    sel = json.loads((root / "scratch/sae/toytest/layer_1/selection.json").read_text())
    assert sel["selection"]["kind"] == "topk" and len(sel["prereg_hash"]) == 16
    main(["exp1-annotate", "toytest", "--layer", "1", "--seed-sweep"])
    shares = pd.read_csv(root / "scratch/sae/toytest/layer_1/class_shares.csv", index_col=0)
    assert abs(shares["share"].sum() - 1) < 1e-6
