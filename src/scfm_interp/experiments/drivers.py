"""Drivers for Experiment 1 (universality, steering) and Experiment 3 probes.

Each driver loads what it needs from the shared layout (frozen SAE selections,
activation caches, held-out cells, spatial datasets listed in
configs/pipeline.yaml) and writes JSON/CSV under results/<experiment>/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..models import get_adapter
from ..sae import SparseAutoencoder, assert_frozen
from ..utils.log import get_logger
from ..utils.seed import rng_for

log = get_logger("scfm.drivers")


def _frozen_sae(paths, prereg, model, layer, device):
    sel = assert_frozen(paths.sae_dir(model, layer) / "selection.json", prereg)
    return SparseAutoencoder.load(sel["selection"]["path"], device=device)


@torch.no_grad()
def cell_profiles(adapter, sae, layer, source, rng, max_cells: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean SAE code over each cell's valid tokens (cell-level units)."""
    out, ids, n = [], [], 0
    dev = next(sae.parameters()).device
    for X, var_idx, cid, obs in source:
        b = adapter.tokenize(X, var_idx, cid, rng, obs=obs)
        h = adapter.forward(b, layers=[layer])["acts"][layer]
        B, L, d = h.shape
        f = sae.encode(h.reshape(-1, d).to(dev).float()).reshape(B, L, -1)
        v = torch.from_numpy(b.valid).to(dev)[..., None].float()
        out.append(((f * v).sum(1) / v.sum(1).clamp_min(1)).half().cpu().numpy())
        ids.append(b.cell_ids)
        n += B
        if n >= max_cells:
            break
    return np.concatenate(out)[:max_cells], np.concatenate(ids)[:max_cells]


def run_universality(cfg, paths, prereg, genes, source_fn, models: dict[str, int], max_cells: int = 50_000,
                     threshold: float = 0.5) -> dict:
    """``models`` maps config name -> analysis layer (frozen selection)."""
    from .exp1_atlas.universality import concepts, match_rates, pairwise_matches

    outdir = paths.results_dir("exp1", "universality")
    outdir.mkdir(parents=True, exist_ok=True)
    profiles, ids_ref = {}, None
    for m, layer in models.items():
        f = outdir / f"profiles_{m}.npz"
        if f.exists():
            z = np.load(f)
            P, ids = z["P"], z["ids"]
        else:
            ad = get_adapter(m, genes)
            sae = _frozen_sae(paths, prereg, m, layer, str(ad.device))
            P, ids = cell_profiles(ad, sae, layer, source_fn(m, "holdout"), rng_for(cfg["seed"], "univ", m), max_cells)
            np.savez(f, P=P, ids=ids)
            del ad
        profiles[m] = (P, ids)
    common = set.intersection(*[set(v[1].tolist()) for v in profiles.values()])
    common = np.array(sorted(common))
    aligned = {}
    for m, (P, ids) in profiles.items():
        pos = {c: i for i, c in enumerate(ids)}
        aligned[m] = P[[pos[c] for c in common]].astype(np.float32)
    mt = pairwise_matches(aligned, threshold)
    mt.to_csv(outdir / "matches.csv", index=False)
    rates = match_rates(aligned, mt)
    rates.to_csv(outdir / "match_rates.csv", index=False)
    cs = concepts(mt, min_models=4)
    res = {"n_cells": int(len(common)), "n_concepts_ge4_models": len(cs), "threshold": threshold,
           "reference": "Geneformer -> multiDGD match 0.16 (Schuster)"}
    (outdir / "summary.json").write_text(json.dumps(res, indent=2))
    return res


def run_steering(cfg, paths, prereg, genes, source_fn, model: str, layer: int, n_features: int = 10,
                 cells_per_type: int = 64) -> dict:
    from .exp1_atlas.steering import fit_celltype_classifier, steering_check

    ad = get_adapter(model, genes)
    sae = _frozen_sae(paths, prereg, model, layer, str(ad.device))
    sel_dir = Path(assert_frozen(paths.sae_dir(model, layer) / "selection.json", prereg)["selection"]["path"]).parent
    classes = pd.read_csv(sel_dir / "feature_classes.csv", index_col=0)
    ident = classes[classes["primary"] == "cell_identity"].sort_values("best_auroc", ascending=False)
    feats = ident.index[:n_features].tolist()
    target_type = ident["best_cell_type"].to_dict()
    null_feats = classes[classes["primary"] != "cell_identity"].index.tolist()
    rng = rng_for(cfg["seed"], "steer", model)
    # collect cells per type from held-out data
    want = set(ident["best_cell_type"].iloc[:n_features]) | {"__other__"}
    pools: dict = {}
    for X, var_idx, cid, obs in source_fn(model, "holdout"):
        for t in obs["cell_type"].astype(str).unique():
            if t in want or len(pools) < len(want) + 3:
                m = obs["cell_type"].astype(str).to_numpy() == t
                pools.setdefault(t, []).append((X[m], var_idx, cid[m], obs[m]))
        if all(sum(len(p[2]) for p in pools.get(t, [])) >= cells_per_type for t in want - {"__other__"}):
            break
    batches = {}
    for t, parts in pools.items():
        X = np.concatenate([p[0] for p in parts])[:cells_per_type]
        ids = np.concatenate([p[2] for p in parts])[:cells_per_type]
        batches[t] = ad.tokenize(X, parts[0][1], ids, rng, obs=pd.concat([p[3] for p in parts]).iloc[:cells_per_type])
    # p99 of each feature from the analysis cache
    from ..utils.shards import ShardReader
    from ..sae.metrics import encode_all

    x = ShardReader(paths.activation_dir(model, layer)).load_all(max_tokens=500_000)
    codes = encode_all(sae, x)
    p99 = {int(f): float(np.quantile(codes[:, f], 0.99)) for f in set(feats) | set(null_feats[:200])}
    kind = ad.cfg.get("steering_readout", "expression" if ad.name in ("scbert", "nicheformer", "transcriptformer", "cellplm") else "classifier")
    clf = None
    if kind == "classifier":
        E = np.concatenate([ad.cell_embedding(b).float().cpu().numpy() for b in batches.values()])
        y = np.concatenate([[t] * b.n_cells for t, b in batches.items()])
        clf = fit_celltype_classifier(E, y)
    res = steering_check(ad, sae, layer, feats, p99, target_type, batches, kind, null_feats[:200], clf=clf, rng=rng)
    out = paths.results_dir("exp1", "steering", f"{model}_L{layer}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {"model": model, "layer": layer, "n_moved": int(sum(r["moved"] for r in res)), "of": len(res),
               "readout": kind, "features": res}
    out.write_text(json.dumps(summary, indent=2, default=float))
    return summary


def run_rsa_probe(cfg, paths, prereg, genes, model: str, layers: list[int], reference: str, ref_path: str,
                  coexpr_source=None, n_genes: int = 2000) -> dict:
    """3d/3e: RSA per layer against a reference gene-similarity source.

    reference: "esm2" (UCE: protein embeddings .pt dict symbol -> tensor),
               "gene2vec" (scBERT: npy rows in panel order + panel file),
               "coexpression" (corpus log-expression correlation)."""
    from .exp3_probes.rsa import coexpression_similarity, cosine_matrix, gene_means, rsa, trend
    from ..utils.shards import ShardReader

    reps = {}
    for l in layers:
        x, meta = ShardReader(paths.activation_dir(model, l)).load_all(with_meta=True)
        g, M = gene_means(x, meta[:, 1])
        reps[l] = (g, M)
    common = set.intersection(*[set(v[0].tolist()) for v in reps.values()])
    if reference == "esm2":
        emb = torch.load(ref_path, map_location="cpu")
        emb = {k.upper(): v for k, v in emb.items()}
        common = [g for g in common if genes.symbol[g].upper() in emb]
        common = common[:n_genes]
        ref = cosine_matrix(np.stack([emb[genes.symbol[g].upper()].float().numpy() for g in common]))
    elif reference == "gene2vec":
        panel_file, npy = ref_path.split(",")
        panel = [l.strip() for l in open(panel_file) if l.strip()]
        G2V = np.load(npy)
        pos = {genes.idx_symbol(s): i for i, s in enumerate(panel)}
        common = [g for g in common if g in pos][:n_genes]
        ref = cosine_matrix(G2V[[pos[g] for g in common]])
    elif reference == "coexpression":
        Xs = []
        for X, var_idx, _, _ in coexpr_source:
            Xs.append((X, var_idx))
            if sum(len(a) for a, _ in Xs) >= 20_000:
                break
        var_idx = Xs[0][1]
        col = {int(g): j for j, g in enumerate(var_idx) if g >= 0}
        common = [g for g in common if g in col][:n_genes]
        X = np.concatenate([a for a, _ in Xs])[:, [col[g] for g in common]].astype(float)
        tot = X.sum(1, keepdims=True); tot[tot == 0] = 1
        ref = coexpression_similarity(np.log1p(X / tot * 1e4))
    else:
        raise ValueError(reference)
    curve = {}
    for l, (g, M) in reps.items():
        pos = {int(x): i for i, x in enumerate(g)}
        curve[l] = rsa(M[[pos[c] for c in common]], ref, rng=np.random.default_rng(0))
    res = {"model": model, "reference": reference, "curve": curve, "trend_with_depth": trend(curve),
           "n_genes": len(common)}
    out = paths.results_dir("exp3", f"rsa_{model}_{reference}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=float))
    return res


def load_spatial(paths, cfg, name: str):
    import anndata as ad_

    spec = next(d for d in cfg["spatial"]["datasets"] if d["name"] == name)
    a = ad_.read_h5ad(paths.resolve(spec["path"]))
    return a, spec


def run_cellplm_spatial(cfg, paths, genes, dataset: str, max_cells: int = 3000) -> dict:
    """3a on one held-out spatial dataset (one section per forward pass)."""
    from .exp3_probes.cellplm_attention import attention_by_layer, masking_test, predictor_shares, shuffled_null

    ad = get_adapter("cellplm", genes)
    a, spec = load_spatial(paths, cfg, dataset)
    sec_key = spec.get("section_key", "section")
    rng = rng_for(cfg["seed"], "3a", dataset)
    paths.results_dir("exp3").mkdir(parents=True, exist_ok=True)
    rows = []
    for sec in a.obs[sec_key].unique()[: spec.get("max_sections", 3)]:
        s = a[a.obs[sec_key] == sec]
        if s.n_obs > max_cells:
            s = s[rng.choice(s.n_obs, max_cells, replace=False)]
        coords = np.asarray(s.obsm["spatial"])[:, :2]
        ct = s.obs["cell_type"].astype(str).to_numpy()
        obs = s.obs.copy()
        obs["x_FOV_px"], obs["y_FOV_px"] = coords[:, 0], coords[:, 1]
        X = s.X.toarray() if hasattr(s.X, "toarray") else np.asarray(s.X)
        var_idx = genes.lookup(s.var_names, "ensembl")
        b = ad.tokenize(X, var_idx, np.arange(s.n_obs), rng, obs=obs)
        batches = np.zeros(s.n_obs)
        for l, W in attention_by_layer(ad, b).items():
            for r in predictor_shares(W, coords, ct, batches, rng):
                rows.append({"section": sec, "layer": l, "input": "spatial", **r})
        shuffled = shuffled_null(coords, ct, rng)
        for l, W in attention_by_layer(ad, b).items():
            for r in predictor_shares(W, shuffled, ct, batches, rng):
                rows.append({"section": sec, "layer": l, "input": "spatial_null_distance", **r})
        ad.cfg["ignore_coords"] = True
        bd = ad.tokenize(X, var_idx, np.arange(s.n_obs), rng, obs=obs)
        ad.cfg["ignore_coords"] = False
        for l, W in attention_by_layer(ad, bd).items():
            for r in predictor_shares(W, coords, ct, batches, rng):
                rows.append({"section": sec, "layer": l, "input": "dissociated", **r})
        mt = [dict(section=sec, layer=l, **masking_test(ad, b, coords, ct, l, rng=rng))
              for l in range(ad.n_layers)]
        pd.DataFrame(mt).to_csv(paths.results_dir("exp3", f"3a_masking_{dataset}_{sec}.csv"), index=False)
    df = pd.DataFrame(rows)
    out = paths.results_dir("exp3", f"3a_attention_{dataset}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return {"rows": len(df), "out": str(out)}


def run_nicheformer_embed(cfg, paths, genes, dataset: str, layers=(-1,)) -> str:
    """3b step 1 (nicheformer container): embeddings + context-swapped embeddings."""
    ad = get_adapter("nicheformer", genes)
    a, spec = load_spatial(paths, cfg, dataset)
    rng = rng_for(cfg["seed"], "3b", dataset)
    X = a.X.toarray() if hasattr(a.X, "toarray") else np.asarray(a.X)
    var_idx = genes.lookup(a.var_names, "ensembl")
    obs = a.obs.copy()
    obs["nf_modality"] = "spatial"
    obs["nf_technology_mean"] = spec.get("technology_mean", "merfish")
    obs["nf_assay"] = spec.get("assay", "merfish")
    obs["nf_specie"] = spec.get("specie", "human")
    E, Es, Ed = [], [], []
    bs = ad.cfg.get("batch_size", 16)
    for s0 in range(0, a.n_obs, bs):
        b = ad.tokenize(X[s0:s0 + bs], var_idx, np.arange(s0, min(s0 + bs, a.n_obs)), rng, obs=obs.iloc[s0:s0 + bs])
        E.append(ad.cell_embedding(b).float().cpu().numpy())
        Ed.append(ad.cell_embedding(ad.swap_context(b, modality="dissociated")).float().cpu().numpy())
    out = paths.results_dir("exp3", f"3b_nicheformer_emb_{dataset}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, emb=np.concatenate(E), emb_dissociated=np.concatenate(Ed))
    return str(out)


def run_niche_probe(cfg, paths, genes, dataset: str, n_niches: int = 10) -> dict:
    """3b step 2 (analysis container): niche beyond composition, context dependence."""
    from sklearn.linear_model import LogisticRegression
    from ..baselines import LDVAEBaseline
    from ..data.spatial import neighbourhood_composition, niche_labels
    from .exp3_probes.nicheformer_probe import niche_beyond_composition

    a, spec = load_spatial(paths, cfg, dataset)
    z = np.load(paths.results_dir("exp3", f"3b_nicheformer_emb_{dataset}.npz"))
    coords = np.asarray(a.obsm["spatial"])[:, :2]
    ct = a.obs["cell_type"].astype(str).to_numpy()
    sections = a.obs[spec.get("section_key", "section")].astype(str).to_numpy()
    comp = neighbourhood_composition(coords, ct, sections=sections)
    niche = a.obs["niche"].astype(str).to_numpy() if "niche" in a.obs else niche_labels(comp, n_niches)
    X = a.X.toarray() if hasattr(a.X, "toarray") else np.asarray(a.X)
    tot = X.sum(1, keepdims=True); tot[tot == 0] = 1
    Xlog = np.log1p(X / tot * 1e4)
    try:
        sc = LDVAEBaseline(n_latent=32).fit(a.copy())
        lat = sc.model.get_latent_representation()
    except Exception as exc:  # scvi-tools missing outside the analysis container
        log.warning("scVI unavailable (%s); scVI arm skipped", exc)
        lat = None
    res = niche_beyond_composition(z["emb"], lat, Xlog, ct, niche, comp.to_numpy(), sections)
    clf = LogisticRegression(max_iter=3000).fit(z["emb"], niche)
    p0, p1 = clf.predict_proba(z["emb"]), clf.predict_proba(z["emb_dissociated"])
    res["modality_swap_tv"] = float(np.abs(p1 - p0).sum(1).mean() / 2)
    out = paths.results_dir("exp3", f"3b_niche_{dataset}.json")
    out.write_text(json.dumps(res, indent=2, default=float))
    return res


def run_tf_order_asymmetry(cfg, paths, genes, pairs: list[tuple[int, int]], cells_X: np.ndarray, var_idx,
                           layer: int, n_cells: int = 64) -> list[dict]:
    """3c causal-order asymmetry with TF-Sapiens (see exp3_probes.transcriptformer_probe)."""
    from .exp3_probes.transcriptformer_probe import order_asymmetry

    ad = get_adapter("tf_sapiens", genes)
    rng = rng_for(cfg["seed"], "3c")

    @torch.no_grad()
    def readout(X_row, order, later):
        b = ad.tokenize(X_row[None], var_idx, np.zeros(1, int), rng, order=[order])
        h = ad.forward(b, layers=[layer])["acts"][layer][0]
        pos = np.flatnonzero(b.gene_idx[0] == later)
        return h[pos].mean(0).float().cpu().numpy() if len(pos) else np.zeros(h.shape[-1])

    cells = cells_X[:n_cells]
    base_orders = [np.flatnonzero(c > 0) for c in cells]
    res = order_asymmetry(readout, cells, var_idx, pairs, base_orders)
    out = paths.results_dir("exp3", f"3c_order_asymmetry_L{layer}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=float))
    return res
