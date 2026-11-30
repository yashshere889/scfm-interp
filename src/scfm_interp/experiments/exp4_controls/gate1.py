"""Gate 1: positive and negative controls for the target-specificity test.

World A (GRN):    data simulated from a known network; train the toy model on
                  unperturbed cells; simulate a CRISPRi screen of 100 regulators;
                  run the full Experiment 2 test. PASS if >= 50% of regulators
                  are detected with the correct direction.
World B (copula): same marginals and covariance, no directed structure; train
                  the same model; screen with knockdowns that do not propagate.
                  PASS if hits <= 5% (false-positive rate).

Both worlds use the identical SAE + Experiment 2 code that scores the real
models (readouts.SAEReadout + specificity.tf_target_specificity), with the
pre-registered parameters. The co-expression dictionary and the random-init
twin are scored as well, so the report shows what each readout does in a world
where the truth is known.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ...baselines import CoexpressionDictionary
from ...data.genes import GeneIndex
from ...data.perturbseq import PerturbData
from ...sae import MultiSAETrainer, SAEConfig, ShuffleBuffer
from ...activations import stream_activations
from ...stats import wilson_interval
from ...utils.log import get_logger
from ..exp2_crispri.readouts import BaselineReadout, SAEReadout
from ..exp2_crispri.run import prepare_tf_inputs, run_readout
from .copula import GaussianCopula, copula_perturb_screen
from .grn_sim import random_grn, regulators_to_knock, simulate, simulate_perturb_screen
from .toy_train import train_toy

log = get_logger("scfm.gate1")


def _to_perturbdata(X, obs, genes: GeneIndex) -> PerturbData:
    import anndata as ad

    a = ad.AnnData(X.astype(np.float32), obs=obs.reset_index(drop=True))
    a.obs_names = [str(i) for i in range(len(obs))]
    a.var["gene_name"] = genes.symbol
    return PerturbData(a)


def _covariates(X: np.ndarray, genes: GeneIndex, in_degree: np.ndarray, rng) -> pd.DataFrame:
    tot = X.sum(1, keepdims=True)
    tot[tot == 0] = 1
    L = np.log1p(X / tot * 1e4)
    return pd.DataFrame({"mean_logexpr": L.mean(0), "annotation_degree": in_degree,
                         "gene_length": rng.lognormal(8, 0.5, X.shape[1]),
                         "gc_content": rng.normal(45, 5, X.shape[1])}, index=genes.symbol)


def run_world(name: str, train_X: np.ndarray, screen: dict, grn, regs, genes: GeneIndex, prereg: dict,
              out_dir: Path, cfg: dict, rng) -> dict:
    out_dir = Path(out_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = cfg.get("device")
    toy = train_toy(train_X, out_dir / "toy.pt", d_model=cfg["d_model"], n_layers=cfg["n_layers"],
                    n_heads=cfg["n_heads"], max_len=cfg["max_len"], epochs=cfg["epochs"],
                    batch_size=cfg["batch_size"], seed=cfg["seed"], device=dev)
    layer = cfg.get("layer", cfg["n_layers"] // 2)
    # SAE on the toy model's residual stream (training cells only)
    src = [(train_X[s:s + 64], np.arange(genes.__len__()), np.arange(s, s + len(train_X[s:s + 64])), None)
           for s in range(0, len(train_X), 64)]
    sae_cfg = SAEConfig(d_model=cfg["d_model"], expansion=cfg["sae_expansion"], k=cfg["sae_k"],
                        kind="topk", seed=0, lr=cfg.get("sae_lr", 1e-3), dead_tokens=cfg.get("dead_tokens", 200_000))
    total = cfg["sae_tokens"]

    def batches():
        while True:
            yield from stream_activations(toy, src, layer, cfg["tokens_per_cell"], rng)

    tr = MultiSAETrainer([sae_cfg], out_dir / "sae", total_tokens=total, batch_size=cfg.get("sae_batch", 1024),
                         device=dev, log_every=10**9)
    tr.resume()
    if not tr.done():
        tr.train(ShuffleBuffer(batches(), capacity=cfg.get("buffer", 50_000), batch_size=cfg.get("sae_batch", 1024),
                               d_model=cfg["d_model"]))
    sae = tr.saes[sae_cfg.name].eval()
    # Experiment 2 on the screen
    pdata = _to_perturbdata(screen["X"], screen["obs"], genes)
    network = {f"G{int(r)}": {f"G{t}": s for t, s in grn.targets(int(r)).items()} for r in regs}
    in_deg = np.array([len(p) for p in grn.parents])
    cov = _covariates(screen["X"][screen["obs"]["gene"].to_numpy() == "non-targeting"], genes, in_deg, rng)
    shared = set(genes.symbol)
    tf_in = prepare_tf_inputs(pdata, list(network), network, [network], cov, shared, genes, prereg, rng)
    readouts = {"toy_sae": SAEReadout(toy, layer, sae, name="toy_sae")}
    twin = toy.random_twin(seed=1)
    twin_sae = _train_twin_sae(twin, src, layer, sae_cfg, out_dir / "sae_twin", total, cfg, rng)
    readouts["random_twin_sae"] = SAEReadout(twin, layer, twin_sae, name="random_twin_sae")
    co = CoexpressionDictionary("nmf", n_components=sae_cfg.n_features, max_iter=200).fit(train_X, np.arange(len(genes)))
    readouts["coexpr_nmf"] = BaselineReadout(co, "coexpr_nmf")
    res = {}
    for k, r in readouts.items():
        df = run_readout(r, tf_in, prereg, out_dir / f"exp2_{k}.jsonl", seed=cfg["seed"], device=dev)
        res[k] = summarise_world(df)
    return res


def _train_twin_sae(twin, src, layer, sae_cfg, out, total, cfg, rng):
    tr = MultiSAETrainer([sae_cfg], out, total_tokens=total, batch_size=cfg.get("sae_batch", 1024),
                         device=cfg.get("device"), log_every=10**9)
    tr.resume()
    if not tr.done():
        def batches():
            while True:
                yield from stream_activations(twin, src, layer, cfg["tokens_per_cell"], rng)
        tr.train(ShuffleBuffer(batches(), capacity=cfg.get("buffer", 50_000), batch_size=cfg.get("sae_batch", 1024),
                               d_model=cfg["d_model"]))
    return tr.saes[sae_cfg.name].eval()


def summarise_world(df: pd.DataFrame) -> dict:
    ok = df[df.status == "ok"]
    n = len(ok)
    hits = int(ok.hit.sum())
    correct = 0
    for _, r in ok[ok.hit].iterrows():
        d = r.get("direction")
        if isinstance(d, dict) and d.get("excess", 0) > 0:
            correct += 1
    p, lo, hi = wilson_interval(hits, n)
    pc, loc, hic = wilson_interval(correct, n)
    return {"n": n, "hits": hits, "hit_rate": p, "hit_ci": [lo, hi], "hits_correct_direction": correct,
            "correct_rate": pc, "correct_ci": [loc, hic]}


def run_gate1(prereg: dict, out_dir: Path, cfg: dict) -> dict:
    rng = np.random.default_rng(cfg["seed"])
    grn = random_grn(n_genes=cfg["n_genes"], n_masters=cfg.get("n_masters", 60),
                     n_regulators=cfg.get("n_regulators", 160), rng=rng)
    genes = GeneIndex.synthetic(cfg["n_genes"])
    regs = regulators_to_knock(grn, cfg["n_knockdowns"], min_targets=prereg["experiment2"]["tf_selection"]["min_known_targets"])
    ref = simulate(grn, 5000, rng=np.random.default_rng(123))
    screen = simulate_perturb_screen(grn, regs, cfg["n_control"], cfg["n_per_kd"], rng=rng, half=ref["half"])
    train = simulate_perturb_screen(grn, [], cfg["n_train"], 0, rng=np.random.default_rng(cfg["seed"] + 1),
                                    half=ref["half"])["X"]
    world_a = run_world("grn", train, screen, grn, regs, genes, prereg, out_dir, cfg, rng)
    cop = GaussianCopula().fit(train, rng)
    train_b = cop.sample(cfg["n_train"], rng)
    screen_b = copula_perturb_screen(cop, regs, screen["kd_factor"], cfg["n_control"], cfg["n_per_kd"], rng=rng)
    world_b = run_world("copula", train_b, screen_b, grn, regs, genes, prereg, out_dir, cfg, rng)
    g = prereg["gate1"]
    a, b = world_a["toy_sae"], world_b["toy_sae"]
    verdict = {"positive_control_pass": a["correct_rate"] >= g["detect_min_fraction"],
               "negative_control_pass": b["hit_rate"] <= g["copula_max_fpr"],
               "n_regulators": int(len(regs))}
    verdict["gate1_pass"] = verdict["positive_control_pass"] and verdict["negative_control_pass"]
    report = {"verdict": verdict, "grn": world_a, "copula": world_b, "config": cfg}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "gate1.json").write_text(json.dumps(report, indent=2, default=float))
    return report
