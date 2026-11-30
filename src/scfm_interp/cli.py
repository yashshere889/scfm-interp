"""``scfm`` command line: one subcommand per pipeline stage.

Every stage is idempotent and resumable (outputs are checked before work
starts; long loops checkpoint), so a pre-empted or timed-out Slurm job can
simply be resubmitted with the same command.

    scfm info
    scfm census-sample                       # viz node (network)
    scfm sanity-check MODEL                  # load, hooks, benchmark reproduction
    scfm probe-layers MODEL                  # best cell-type probe layer -> layers.json
    scfm extract MODEL [--layers ...]        # 10M-token analysis caches
    scfm sae-train MODEL --layer L --group G # one group of the sweep (array task)
    scfm sae-eval MODEL --layer L            # VE, dead, ERS, probe retention
    scfm sae-select MODEL --layer L --freeze # pre-registered choice
    scfm gate1                               # Experiment 4 positive/negative controls
    scfm exp2-prepare --cell-line k562 --gt trrust
    scfm exp2-run MODEL --layer L | --baseline coexpr_nmf|coexpr_ica|ldvae | --random-init
    scfm exp2-summary
    scfm exp1-annotate MODEL --layer L [--seed-sweep]
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .config import config_hash, load_config, load_model_config, load_yaml, CONFIG_DIR
from .paths import get_paths
from .utils.log import get_logger
from .utils.seed import rng_for, seed_everything

log = get_logger("scfm.cli")


def _ctx(args):
    cfg = load_config("pipeline.yaml")
    paths = get_paths(cfg)
    import os

    prereg = load_yaml(os.environ.get("SCFM_PREREG", CONFIG_DIR / "prereg.yaml"))
    seed_everything(cfg["seed"])
    return cfg, paths, prereg


def _genes(paths):
    from .data.genes import GeneIndex

    p = paths.raw_data / cfg_corpus_name() / "gene_index.tsv"
    if not p.exists():
        raise SystemExit(f"gene index missing: {p} (run `scfm census-sample` on a viz node)")
    return GeneIndex.load(p)


def cfg_corpus_name() -> str:
    return load_config("pipeline.yaml")["corpus"]["name"]


def _source(cfg, paths, genes, split="train", max_cells=None, batch_cells=None, model_cfg=None, seed=0):
    from .data.census import AnnDataSource, corpus_files

    bs = batch_cells or (model_cfg or {}).get("batch_size", 32)
    return AnnDataSource(corpus_files(paths, cfg["corpus"]["name"]), genes, batch_cells=bs, split=split,
                         max_cells=max_cells, shuffle_files=True, seed=seed)


def _layers_file(paths, model):
    return paths.results_dir("layers", f"{model}.json")


def _model_layers(paths, model, adapter_n_layers):
    from .activations import resolve_layers

    mc = load_model_config(model)
    f = _layers_file(paths, model)
    best = json.loads(f.read_text())["best"] if f.exists() else None
    if mc["layers"] != "all" and best is None:
        raise SystemExit(f"run `scfm probe-layers {model}` first (layer spec {mc['layers']})")
    return resolve_layers(mc["layers"], adapter_n_layers, best)


# --------------------------------------------------------------------------- stages
def cmd_info(args):
    cfg, paths, prereg = _ctx(args)
    print(json.dumps({"paths": {k: str(paths.resolve(k)) for k in cfg["paths"]},
                      "prereg_hash": config_hash(prereg)}, indent=2))


def cmd_census_sample(args):
    from .data.census import sample_census

    cfg, paths, _ = _ctx(args)
    c = cfg["corpus"]
    man = sample_census(paths.raw_data / c["name"], n_cells=args.n_cells or c["n_cells"], min_tissues=c["min_tissues"],
                        census_version=c["census_version"], exclude_dataset_ids=c["exclude_dataset_ids"],
                        exclude_donor_ids=c["exclude_donor_ids"], holdout_cells=c["holdout_cells"],
                        part_size=c["part_size"], seed=cfg["seed"])
    print(json.dumps({k: man[k] for k in ("n_cells", "n_holdout")}, indent=1))


def cmd_sanity_check(args):
    import torch
    from .models import get_adapter
    from sklearn.model_selection import cross_val_score
    from sklearn.neighbors import KNeighborsClassifier

    cfg, paths, _ = _ctx(args)
    genes = _genes(paths)
    ad = get_adapter(args.model, genes)
    rng = rng_for(cfg["seed"], "sanity", args.model)
    src = _source(cfg, paths, genes, split="holdout", max_cells=args.cells, model_cfg=ad.cfg)
    X, var_idx, ids, obs = next(iter(src))
    b = ad.tokenize(X, var_idx, ids, rng, obs=obs)
    out = ad.forward(b, layers=list(range(ad.n_layers)), return_outputs=True)
    same = ad.forward(b, patch={0: lambda h: h}, return_outputs=True)
    report = {"model": args.model, **ad.summary(), "vocab_size": int(len(ad.vocabulary())),
              "acts_shapes": {l: list(v.shape) for l, v in out["acts"].items()},
              "identity_patch_ok": bool(all(torch.allclose(out["acts"][l], same["acts"][l], atol=1e-4)
                                            for l in out["acts"] if l in same["acts"]) if same["acts"] else True)}
    # embedding benchmark on held-out Census cells: kNN label transfer
    embs, labels = [], []
    for X, var_idx, ids, obs in _source(cfg, paths, genes, split="holdout", max_cells=args.cells, model_cfg=ad.cfg):
        bb = ad.tokenize(X, var_idx, ids, rng, obs=obs)
        embs.append(ad.cell_embedding(bb).float().cpu().numpy())
        labels.append(obs[cfg["activations"]["cell_type_column"]].astype(str).to_numpy())
    E, y = np.concatenate(embs), np.concatenate(labels)
    keep = pd.Series(y).map(pd.Series(y).value_counts()) >= 10
    acc = cross_val_score(KNeighborsClassifier(15), E[keep], y[keep], cv=5).mean() if keep.sum() > 50 else float("nan")
    report["knn_label_transfer_acc"] = float(acc)
    exp = ad.cfg.get("benchmark", {}).get("expected")
    report["benchmark"] = ad.cfg.get("benchmark")
    report["benchmark_reproduced"] = None if exp is None else bool(abs(acc - exp) <= ad.cfg["benchmark"].get("tolerance", 0.05))
    if ad.name == "uce":  # nested-tensor equivalence (hooks need dense tensors)
        ad.model.transformer_encoder.enable_nested_tensor = True
        e1 = ad.cell_embedding(b)
        ad.model.transformer_encoder.enable_nested_tensor = False
        report["uce_nested_tensor_equivalent"] = bool(torch.allclose(e1, ad.cell_embedding(b), atol=1e-4))
    p = paths.results_dir("sanity", f"{args.model}.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


def cmd_probe_layers(args):
    from .activations.extract import mean_pooled_layers, probe_best_layer
    from .models import get_adapter

    cfg, paths, _ = _ctx(args)
    genes = _genes(paths)
    ad = get_adapter(args.model, genes)
    rng = rng_for(cfg["seed"], "probe", args.model)
    src = _source(cfg, paths, genes, split="train", max_cells=cfg["activations"]["probe_cells"], model_cfg=ad.cfg)
    pooled, cells, obs = mean_pooled_layers(ad, src, list(range(ad.n_layers)), cfg["activations"]["probe_cells"], rng)
    labels = pd.concat(obs)[cfg["activations"]["cell_type_column"]].astype(str).to_numpy()[: len(cells)]
    vc = pd.Series(labels).value_counts()
    keep = np.isin(labels, vc[vc >= 20].index)
    best, scores = probe_best_layer({l: v[keep] for l, v in pooled.items()}, labels[keep])
    f = _layers_file(paths, args.model)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"best": int(best), "scores": scores}, indent=2))
    print(f"{args.model}: best probe layer {best}")


def cmd_extract(args):
    from .activations import extract_to_cache
    from .models import get_adapter

    cfg, paths, _ = _ctx(args)
    genes = _genes(paths)
    ad = get_adapter(args.model, genes)
    layers = args.layers or _model_layers(paths, args.model, ad.n_layers)
    a = cfg["activations"]
    src = _source(cfg, paths, genes, split="train", model_cfg=ad.cfg, seed=cfg["seed"] + 7)
    mito = np.array([s.upper().startswith("MT-") for s in genes.symbol])
    cells = []

    def recording(source):  # per-cell technical covariates for Experiment 1
        for X, var_idx, ids, obs in source:
            Xd = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
            lib = Xd.sum(1)
            mt = Xd[:, (var_idx >= 0) & mito[np.clip(var_idx, 0, None)]].sum(1)
            rec = pd.DataFrame({"cell": ids, "library_size": lib, "pct_mito": mt / np.maximum(lib, 1)})
            for col in ("cell_type", "assay", "dataset_id", "tissue_general", "donor_id"):
                if obs is not None and col in obs:
                    rec[col] = obs[col].astype(str).to_numpy()
            cells.append(rec)
            yield X, var_idx, ids, obs

    extract_to_cache(ad, recording(src), layers, paths, args.model, a["tokens_per_cell"], a["analysis_cache_tokens"],
                     rng_for(cfg["seed"], "cache", args.model), a["shard_tokens"])
    if cells:
        out = paths.activation_cache / args.model / "cells.csv"
        pd.concat(cells).drop_duplicates("cell").to_csv(out, index=False)


def _sweep(cfg, d_model):
    from .sae import group_configs, sweep_configs

    s = cfg["sae"]
    cfgs = sweep_configs(d_model, s["expansions"], s["ks"], s["kinds"], s["seeds"], s["lr"], s["dead_tokens"])
    return group_configs(cfgs, float(s["group_max_params"]))


def cmd_sae_groups(args):
    cfg, _, _ = _ctx(args)
    d = int(load_model_config(args.model)["d_model"]) if "d_model" in load_model_config(args.model) else args.d_model
    print(len(_sweep(cfg, d)))


def cmd_sae_train(args):
    from .activations import stream_activations
    from .models import get_adapter
    from .sae import MultiSAETrainer, ShuffleBuffer
    from .utils.shards import ShardReader

    cfg, paths, _ = _ctx(args)
    genes = _genes(paths)
    ad = get_adapter(args.model, genes, load=not args.from_cache)
    d = ad.d_model if not args.from_cache else ShardReader(paths.activation_dir(args.model, args.layer)).d_model
    groups = _sweep(cfg, d)
    if args.configs == "chosen":
        sel = json.loads((paths.sae_dir(args.model, args.chosen_from) / "selection.json").read_text())["selection"]
        group = [c for g in groups for c in g if c.kind == sel["kind"] and c.expansion == sel["expansion"]
                 and c.k == sel["k"]]
    else:
        group = groups[args.group]
    s, a = cfg["sae"], cfg["activations"]
    out = paths.sae_dir(args.model, args.layer, f"group_{args.group}" if args.configs != "chosen" else "chosen")
    tr = MultiSAETrainer(group, out, total_tokens=a["sae_training_tokens"], batch_size=s["batch_size"],
                         checkpoint_minutes=cfg["compute"]["checkpoint_every_minutes"])
    tr.resume()
    if tr.done():
        log.info("already complete: %s", out)
        return
    rng = rng_for(cfg["seed"], "sae_stream", args.model, args.layer, args.group, tr.step)
    if args.from_cache:
        r = ShardReader(paths.activation_dir(args.model, args.layer))
        stream = r.iter_batches(s["batch_size"], rng, epochs=10**6)
    else:
        src = _source(cfg, paths, genes, split="train", model_cfg=ad.cfg, seed=int(rng.integers(1 << 30)))

        def endless():
            while True:
                yield from stream_activations(ad, src, args.layer, a["tokens_per_cell"], rng)

        stream = ShuffleBuffer(endless(), a["buffer_tokens"], s["batch_size"], d, seed=int(rng.integers(1 << 30)))
    res = tr.train(stream)
    if res["status"] == "interrupted":
        sys.exit(99)  # sbatch wrapper requeues on this code


def cmd_sae_eval(args):
    import torch
    from .models import get_adapter
    from .sae import SparseAutoencoder, reconstruction_metrics, probe_retention
    from .sae.metrics import compute_ers_with_adapter
    from .utils.shards import ShardReader

    cfg, paths, prereg = _ctx(args)
    genes = _genes(paths)
    q = prereg["sae_quality"]
    ad = get_adapter(args.model, genes)
    r = ShardReader(paths.activation_dir(args.model, args.layer))
    x, meta = r.load_all(max_tokens=q["eval_tokens"], with_meta=True)
    # held-out batch of cells for ERS / probe retention
    rng = rng_for(cfg["seed"], "sae_eval", args.model)
    src = _source(cfg, paths, genes, split="holdout", max_cells=q["ers_cells"], model_cfg=ad.cfg)
    rows = []
    for sae_path in sorted(paths.sae_dir(args.model, args.layer).glob("group_*/*/sae.pt")):
        sae = SparseAutoencoder.load(sae_path, device=str(ad.device))
        m = reconstruction_metrics(sae, x)
        ers_vals, orig, rec, labels = [], [], [], []
        for X, var_idx, ids, obs in src:
            b = ad.tokenize(X, var_idx, ids, rng, obs=obs)
            ers_vals.append(compute_ers_with_adapter(ad, b, args.layer, sae)["ers"])
            h = ad.forward(b, layers=[args.layer])["acts"][args.layer]
            v = torch.from_numpy(b.valid).to(h.device)[..., None].float()
            with torch.no_grad():
                hr = sae(h.reshape(-1, h.shape[-1]).float())[0].reshape(h.shape)
            orig.append(((h.float() * v).sum(1) / v.sum(1).clamp_min(1)).cpu().numpy())
            rec.append(((hr * v).sum(1) / v.sum(1).clamp_min(1)).cpu().numpy())
            labels.append(obs[cfg["activations"]["cell_type_column"]].astype(str).to_numpy())
        lab = np.concatenate(labels)
        vc = pd.Series(lab).value_counts()
        keep = np.isin(lab, vc[vc >= 10].index)
        pr = probe_retention(np.concatenate(orig)[keep], np.concatenate(rec)[keep], lab[keep])
        c = sae.cfg
        rows.append({"name": c.name, "kind": c.kind, "expansion": c.expansion, "k": c.k, "seed": c.seed,
                     "n_features": c.n_features, **m, "ers": float(np.mean(ers_vals)),
                     "probe_retention": pr["retention"], "path": str(sae_path)})
    df = pd.DataFrame(rows)
    out = paths.sae_dir(args.model, args.layer) / "metrics.csv"
    df.to_csv(out, index=False)
    print(df.to_string())


def cmd_sae_select(args):
    from .sae import freeze_selection, select_sae

    cfg, paths, prereg = _ctx(args)
    d = paths.sae_dir(args.model, args.layer)
    df = pd.read_csv(d / "metrics.csv")
    sel = select_sae(df, prereg["sae_quality"]["min_probe_retention"], prereg["sae_quality"]["max_dead_fraction"])
    sel["path"] = df.set_index("name").loc[sel["chosen"], "path"]
    print(json.dumps({k: sel[k] for k in ("chosen", "kind", "expansion", "k", "seed")}, indent=1))
    if args.freeze:
        freeze_selection(sel, df, d / "selection.json", prereg)
        log.info("frozen %s", d / "selection.json")


def cmd_gate1(args):
    from .experiments.exp4_controls.gate1 import run_gate1

    cfg, paths, prereg = _ctx(args)
    g = dict(cfg["gate1"])
    if args.quick:
        g.update(n_genes=300, n_knockdowns=20, n_control=400, n_per_kd=80, n_train=4000, d_model=64, n_layers=4,
                 n_heads=4, max_len=300, epochs=4, layer=2, sae_expansion=4, sae_k=16, sae_tokens=300_000,
                 tokens_per_cell=30, buffer=30_000, sae_batch=512, dead_tokens=100_000)
    rep = run_gate1(prereg, paths.results_dir("gate1"), g)
    print(json.dumps(rep["verdict"], indent=1))


def cmd_exp2_prepare(args):
    import anndata as ad_
    from .data import ground_truth as gt
    from .data.covariates import build_covariates, expression_stats, sequence_covariates
    from .data.annotations import annotation_degree, load_all
    from .data.perturbseq import PerturbData, select_tfs
    from .data.vocab import shared_symbols
    from .experiments.exp2_crispri.run import prepare_tf_inputs
    from .models import REFERENCE_MODELS, TARGET_MODELS, get_adapter

    cfg, paths, prereg = _ctx(args)
    genes = _genes(paths)
    G = cfg["ground_truth"]
    nets = {"trrust": gt.load_trrust(paths.resolve(G["trrust"])),
            "dorothea_ab": gt.load_dorothea(paths.resolve(G["dorothea"]))}
    if Path(paths.resolve(G["chip_atlas_dir"])).exists():
        nets["chip_atlas"] = gt.load_chip_atlas(paths.resolve(G["chip_atlas_dir"]))
    vocab_file = paths.results_dir("vocab", "shared_symbols.json")
    if vocab_file.exists():
        shared = set(json.loads(vocab_file.read_text()))
    else:
        vocabs = {m: get_adapter(m, genes).vocabulary() for m in TARGET_MODELS + REFERENCE_MODELS}
        shared = shared_symbols(vocabs, genes)
        vocab_file.parent.mkdir(parents=True, exist_ok=True)
        vocab_file.write_text(json.dumps(sorted(shared)))
    pdata = PerturbData(ad_.read_h5ad(paths.resolve(cfg["perturbseq"][args.cell_line]), backed="r"))
    rng = rng_for(cfg["seed"], "exp2", args.cell_line, args.gt)
    sel_net = gt.union(nets["trrust"], nets["dorothea_ab"])  # selection criterion: TRRUST or DoRothEA A-B
    ts = prereg["experiment2"]["tf_selection"]
    sel = select_tfs(pdata, sel_net, shared, rng, max_kd_ratio=ts["max_knockdown_ratio"],
                     min_cells=ts["min_perturbed_cells"], min_targets=ts["min_known_targets"])
    paths.results_dir("exp2").mkdir(parents=True, exist_ok=True)
    sel.to_csv(paths.results_dir("exp2", f"tf_selection_{args.cell_line}.csv"), index=False)
    tfs = sel[sel.passes]["tf"].tolist()
    log.info("%d TFs pass selection in %s (plan target: %d)", len(tfs), args.cell_line,
             prereg["experiment2"]["tf_selection"]["target_n_tfs"])
    sets = load_all({k: paths.resolve(G[k]) for k in ("go_gmt", "reactome_gmt", "hgnc")}, genes.symbol)
    expr = expression_stats(_source(cfg, paths, genes, batch_cells=256), genes)
    seq = sequence_covariates(paths.resolve(G["sequence_covariates"]), genes)
    cov = build_covariates(expr, seq, annotation_degree(sets))
    tf_in = prepare_tf_inputs(pdata, tfs, nets[args.gt], list(nets.values()), cov, shared, genes, prereg, rng)
    out = paths.results_dir("exp2", f"inputs_{args.cell_line}_{args.gt}.pkl")
    with open(out, "wb") as fh:
        pickle.dump(tf_in, fh)
    log.info("wrote %s", out)


def cmd_exp2_run(args):
    import torch
    from .baselines import CoexpressionDictionary
    from .experiments.exp2_crispri.readouts import BaselineReadout, DecoderReadout, SAEReadout
    from .experiments.exp2_crispri.run import run_readout
    from .models import get_adapter
    from .sae import SparseAutoencoder, assert_frozen

    cfg, paths, prereg = _ctx(args)
    genes = _genes(paths)
    with open(paths.results_dir("exp2", f"inputs_{args.cell_line}_{args.gt}.pkl"), "rb") as fh:
        tf_in = pickle.load(fh)
    tag = f"{args.cell_line}_{args.gt}"
    if args.baseline:
        method = args.baseline.split("_")[-1]
        if args.baseline.startswith("coexpr"):
            Xfit = np.concatenate([X for X, *_ in _source(cfg, paths, genes, max_cells=200_000, batch_cells=1024)])
            var_idx = next(iter(_source(cfg, paths, genes, max_cells=1, batch_cells=1)))[1]
            sel = assert_frozen(paths.sae_dir(args.match_model, args.layer) / "selection.json", prereg)
            n_comp = sel["selection"]["expansion"] * int(load_model_config(args.match_model)["d_model"])
            readout = BaselineReadout(CoexpressionDictionary(method, n_comp).fit(Xfit, var_idx), args.baseline)
        else:
            raise SystemExit("ldvae baseline: run `scfm exp2-ldvae` (needs the analysis container with scvi-tools)")
        name = args.baseline
    else:
        ad = get_adapter(args.model, genes)
        if args.random_init:
            ad = ad.random_twin(seed=cfg["seed"])
        if ad.token_level:
            sel = assert_frozen(paths.sae_dir(args.model + ("_rand" if args.random_init else ""), args.layer)
                                / "selection.json", prereg)
            sae = SparseAutoencoder.load(sel["selection"]["path"], device=str(ad.device))
            readout = SAEReadout(ad, args.layer, sae)
        else:
            readout = DecoderReadout(ad)
        name = readout.name + ("_rand" if args.random_init else "")
    run_readout(readout, tf_in, prereg, paths.results_dir("exp2", tag, f"{name}.jsonl"), seed=cfg["seed"])


def cmd_exp2_summary(args):
    from .experiments.exp2_crispri.run import beats_baseline, h2_decision, h3_test, hit_rate, load_results

    cfg, paths, prereg = _ctx(args)
    d = paths.results_dir("exp2", f"{args.cell_line}_{args.gt}")
    res = {p.stem: load_results(p) for p in sorted(d.glob("*.jsonl"))}
    rates = {k: hit_rate(v) for k, v in res.items()}
    summary = {"rates": rates}
    baselines = [k for k in res if k.startswith("coexpr") or k.startswith("ldvae") or k.endswith("_rand")]
    summary["beats_baselines"] = {m: {b: beats_baseline(res[m], res[b]) for b in baselines}
                                  for m in res if m not in baselines}
    refs = [k for k in res if k.startswith(("geneformer", "scgpt")) and not k.endswith("_rand")]
    summary["H2"] = h2_decision({k: v for k, v in rates.items() if k not in baselines}, refs,
                                prereg["hypotheses"]["H2"]["threshold_rate"])
    summary["H3"] = h3_test(res, prereg["hypotheses"]["H3"]["groups"], prereg["hypotheses"]["H3"]["min_gap_pp"])
    out = d / "summary.json"
    out.write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({"rates": {k: (v["hits"], v["n"], round(v["rate"], 3)) for k, v in rates.items()},
                      "H2": summary["H2"], "H3": summary["H3"]}, indent=1, default=float))


def cmd_exp1_annotate(args):
    from .data.annotations import annotation_degree, load_all
    from .experiments.exp1_atlas import features as F
    from .sae import SparseAutoencoder, assert_frozen
    from .stats.matching import covariate_bins
    from .utils.shards import ShardReader

    cfg, paths, prereg = _ctx(args)
    genes = _genes(paths)
    sel = assert_frozen(paths.sae_dir(args.model, args.layer) / "selection.json", prereg) if not args.sae else None
    sae_paths = [args.sae] if args.sae else [sel["selection"]["path"]]
    if args.seed_sweep:  # the chosen configuration's three seeds (class-share CIs)
        s = sel["selection"]
        sae_paths = sorted(str(p) for p in paths.sae_dir(args.model, args.layer).glob(
            f"group_*/{s['kind']}_x{s['expansion']}_k{s['k']}_s*/sae.pt"))
    r = ShardReader(paths.activation_dir(args.model, args.layer))
    acts, meta = r.load_all(with_meta=True)
    G = cfg["ground_truth"]
    sets = load_all({k: paths.resolve(G[k]) for k in ("go_gmt", "reactome_gmt", "hgnc")}, genes.symbol)
    deg = annotation_degree(sets)
    from .data.covariates import sequence_covariates

    cells_csv = paths.activation_cache / args.model / "cells.csv"
    cells = pd.read_csv(cells_csv).set_index("cell") if cells_csv.exists() else None
    seq = sequence_covariates(paths.resolve(G["sequence_covariates"]), genes) \
        if Path(paths.resolve(G["sequence_covariates"])).exists() else pd.DataFrame()
    labels_per_seed = []
    for sp in sae_paths:
        sae = SparseAutoencoder.load(sp)
        T = F.feature_tables(sae, acts, meta, genes.symbol)
        tops = F.top_genes(T.gene_profile, prereg["feature_annotation"]["top_genes"])
        universe = [g for g in T.gene_profile.index if g]
        cov = pd.DataFrame({"expr": T.gene_profile.mean(1), "deg": [deg.get(g, 0) for g in T.gene_profile.index]},
                           index=T.gene_profile.index)
        strata = covariate_bins(cov.loc[universe], 5).astype(str).agg("|".join, axis=1)
        enrich = F.enrichment_calls(tops, sets, universe, strata, prereg["feature_annotation"])
        auroc = F.cell_type_auroc(T.cell_profile, cells["cell_type"]) if cells is not None and "cell_type" in cells else pd.DataFrame()
        arch = pd.DataFrame({"position": T.token_pos_rho})
        tech_cols = [c for c in ("library_size", "pct_mito", "assay", "dataset_id") if cells is not None and c in cells]
        tech = F.technical_scores(T.cell_profile, T.gene_profile, cells[tech_cols] if tech_cols else pd.DataFrame(index=T.cell_profile.index),
                                  seq[[c for c in ("gene_length", "gc_content") if c in seq]] if len(seq) else pd.DataFrame(index=T.gene_profile.index))
        lab = F.classify_features(sae.cfg.n_features, auroc, tech, enrich, arch)
        labels_per_seed.append(lab)
        out = Path(sp).parent
        lab.to_csv(out / "feature_classes.csv")
        enrich.to_csv(out / "feature_enrichment.csv", index=False)
        json.dump({str(k): v for k, v in tops.items()}, open(out / "feature_top_genes.json", "w"))
    shares = F.class_shares_with_ci(labels_per_seed)
    shares.to_csv(paths.sae_dir(args.model, args.layer) / "class_shares.csv")
    print(shares.to_string())


def _source_fn(cfg, paths, genes):
    def fn(model, split):
        return _source(cfg, paths, genes, split=split, model_cfg=load_model_config(model))
    return fn


def cmd_exp1_universality(args):
    from .experiments.drivers import run_universality

    cfg, paths, prereg = _ctx(args)
    genes = _genes(paths)
    models = dict(m.split(":") for m in args.models)
    print(json.dumps(run_universality(cfg, paths, prereg, genes, _source_fn(cfg, paths, genes),
                                      {k: int(v) for k, v in models.items()}, args.cells), indent=1))


def cmd_exp1_steering(args):
    from .experiments.drivers import run_steering

    cfg, paths, prereg = _ctx(args)
    genes = _genes(paths)
    r = run_steering(cfg, paths, prereg, genes, _source_fn(cfg, paths, genes), args.model, args.layer)
    print(f"{args.model} L{args.layer}: {r['n_moved']}/{r['of']} steering checks moved the output")


def cmd_exp3(args):
    from .experiments import drivers as D

    cfg, paths, prereg = _ctx(args)
    genes = _genes(paths)
    if args.probe == "rsa":
        src = _source(cfg, paths, genes, batch_cells=512) if args.reference == "coexpression" else None
        r = D.run_rsa_probe(cfg, paths, prereg, genes, args.model, args.layers, args.reference, args.ref_path, src)
        print(json.dumps({"trend": r["trend_with_depth"], "n_genes": r["n_genes"]}))
    elif args.probe == "cellplm-spatial":
        print(D.run_cellplm_spatial(cfg, paths, genes, args.dataset))
    elif args.probe == "nicheformer-embed":
        print(D.run_nicheformer_embed(cfg, paths, genes, args.dataset))
    elif args.probe == "niche-probe":
        print(json.dumps(D.run_niche_probe(cfg, paths, genes, args.dataset), indent=1, default=float))
    else:
        raise SystemExit(f"unknown probe {args.probe}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="scfm")
    sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("info").set_defaults(fn=cmd_info)
    c = sp.add_parser("census-sample"); c.add_argument("--n-cells", type=int); c.set_defaults(fn=cmd_census_sample)
    c = sp.add_parser("sanity-check"); c.add_argument("model"); c.add_argument("--cells", type=int, default=2000)
    c.set_defaults(fn=cmd_sanity_check)
    c = sp.add_parser("probe-layers"); c.add_argument("model"); c.set_defaults(fn=cmd_probe_layers)
    c = sp.add_parser("extract"); c.add_argument("model"); c.add_argument("--layers", type=int, nargs="*")
    c.set_defaults(fn=cmd_extract)
    c = sp.add_parser("sae-groups"); c.add_argument("model"); c.add_argument("--d-model", type=int)
    c.set_defaults(fn=cmd_sae_groups)
    c = sp.add_parser("sae-train"); c.add_argument("model"); c.add_argument("--layer", type=int, required=True)
    c.add_argument("--group", type=int, default=0); c.add_argument("--from-cache", action="store_true")
    c.add_argument("--configs", choices=["sweep", "chosen"], default="sweep")
    c.add_argument("--chosen-from", type=int, help="layer whose frozen selection defines the config")
    c.set_defaults(fn=cmd_sae_train)
    c = sp.add_parser("sae-eval"); c.add_argument("model"); c.add_argument("--layer", type=int, required=True)
    c.set_defaults(fn=cmd_sae_eval)
    c = sp.add_parser("sae-select"); c.add_argument("model"); c.add_argument("--layer", type=int, required=True)
    c.add_argument("--freeze", action="store_true"); c.set_defaults(fn=cmd_sae_select)
    c = sp.add_parser("gate1"); c.add_argument("--quick", action="store_true"); c.set_defaults(fn=cmd_gate1)
    c = sp.add_parser("exp2-prepare"); c.add_argument("--cell-line", default="k562")
    c.add_argument("--gt", default="trrust", choices=["trrust", "dorothea_ab", "chip_atlas"])
    c.set_defaults(fn=cmd_exp2_prepare)
    c = sp.add_parser("exp2-run"); c.add_argument("model", nargs="?"); c.add_argument("--layer", type=int)
    c.add_argument("--baseline", choices=["coexpr_nmf", "coexpr_ica", "ldvae"]); c.add_argument("--match-model")
    c.add_argument("--random-init", action="store_true"); c.add_argument("--cell-line", default="k562")
    c.add_argument("--gt", default="trrust"); c.set_defaults(fn=cmd_exp2_run)
    c = sp.add_parser("exp2-summary"); c.add_argument("--cell-line", default="k562"); c.add_argument("--gt", default="trrust")
    c.set_defaults(fn=cmd_exp2_summary)
    c = sp.add_parser("exp1-annotate"); c.add_argument("model"); c.add_argument("--layer", type=int, required=True)
    c.add_argument("--sae"); c.add_argument("--seed-sweep", action="store_true"); c.set_defaults(fn=cmd_exp1_annotate)
    c = sp.add_parser("exp1-universality"); c.add_argument("models", nargs="+", help="name:layer ...")
    c.add_argument("--cells", type=int, default=50_000); c.set_defaults(fn=cmd_exp1_universality)
    c = sp.add_parser("exp1-steering"); c.add_argument("model"); c.add_argument("--layer", type=int, required=True)
    c.set_defaults(fn=cmd_exp1_steering)
    c = sp.add_parser("exp3"); c.add_argument("probe", choices=["rsa", "cellplm-spatial", "nicheformer-embed", "niche-probe"])
    c.add_argument("--model"); c.add_argument("--layers", type=int, nargs="*"); c.add_argument("--reference")
    c.add_argument("--ref-path"); c.add_argument("--dataset"); c.set_defaults(fn=cmd_exp3)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
