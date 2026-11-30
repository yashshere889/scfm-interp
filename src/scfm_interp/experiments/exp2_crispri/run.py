"""Experiment 2 driver: all TFs for one readout, then summaries.

``prepare_tf_inputs`` builds, for each selected TF, the perturbed / matched
control cells, the target list (within the shared vocabulary) and matched
non-targets; it is computed once and shared by every readout so models differ
only in representation. ``run_readout`` scores one readout over all TFs and
writes one JSON line per TF (resumable: TFs already in the file are skipped).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from ...data.perturbseq import PerturbData, matched_controls, pseudobulk_de
from ...stats import bootstrap_diff, match_genes, wilson_interval
from ...utils.log import get_logger
from .specificity import tf_target_specificity

log = get_logger("scfm.exp2")


def prepare_tf_inputs(pdata: PerturbData, tfs: Sequence[str], network: dict, all_networks: Sequence[dict],
                      covariates: pd.DataFrame, shared_symbols: set, genes, prereg: dict,
                      rng: np.random.Generator, coexpr: dict | None = None) -> list[dict]:
    cfg = prereg["experiment2"]
    nt_cfg = cfg["nontargets"]
    var_symbols = (pdata.adata.var["gene_name"] if "gene_name" in pdata.adata.var else pdata.adata.var_names)
    var_symbols = np.asarray(var_symbols).astype(str)
    var_gene_idx = genes.lookup(var_symbols, "symbol")
    cov = covariates.loc[[g for g in covariates.index if g in shared_symbols]]
    match_cols = list(nt_cfg["match_on"])
    out = []
    for tf in tfs:
        rows = pdata.cells_for(tf)
        if len(rows) > cfg["cells"]["max_perturbed_cells"]:
            rows = np.sort(rng.choice(rows, cfg["cells"]["max_perturbed_cells"], replace=False))
        ctrl = matched_controls(pdata, rows, rng, n=len(rows))
        Xp, Xc = pdata.X(rows), pdata.X(ctrl)
        de = pseudobulk_de(Xp, Xc, q=nt_cfg.get("de_q", 0.05))
        de.index = var_symbols
        de = de[~de.index.duplicated()]
        targets = [g for g in network.get(tf, {}) if g in shared_symbols and g != tf]
        known = set()
        for net in all_networks if nt_cfg["exclude_known_targets_any_source"] else [network]:
            known |= set(net.get(tf, {}))
        exclude_de = nt_cfg.get("exclude_de_q") is not None
        cand = [g for g in cov.index if g not in known and g != tf and g in de.index
                and not (exclude_de and de.loc[g, "de"])]
        c = cov[match_cols].copy()
        weights = {}
        if nt_cfg.get("match_on_abs_change"):
            # compare targets with *equally changed* non-targets (own-expression confound):
            # |standardised change| of the gene's own log-expression, the same scale as the
            # test's |d|
            c["abs_change"] = de["d"].abs().reindex(c.index).fillna(0.0)
            weights["abs_change"] = float(nt_cfg.get("abs_change_weight", 3.0))
        if nt_cfg.get("match_on_coexpression_with_tf") and coexpr is not None and tf in coexpr:
            c["coexpr_tf"] = coexpr[tf].reindex(c.index).fillna(0)
        m = match_genes(targets, cand, c, k=nt_cfg["per_target"], rng=rng,
                        n_bins=nt_cfg.get("n_bins"), weights=weights)
        logfc = {genes.idx_symbol(g): float(de.loc[g, "logfc"]) for g in targets if g in de.index}
        out.append({"tf": tf, "rows": rows, "ctrl": ctrl, "Xp": Xp, "Xc": Xc, "var_gene_idx": var_gene_idx,
                    "targets": genes.lookup(targets, "symbol"), "nontargets": genes.lookup(m["matches"], "symbol"),
                    "tf_gene": genes.idx_symbol(tf), "logfc": logfc, "match_exact_fraction": m["exact_fraction"],
                    "balance": _balance(targets, m["matches"], c),
                    "obs_p": pdata.obs.iloc[rows], "obs_c": pdata.obs.iloc[ctrl]})
    return out


def _balance(targets, matches, cov) -> dict:
    from ...stats.matching import balance_table

    if not targets or not matches:
        return {}
    return balance_table(targets, matches, cov)["smd"].round(3).to_dict()


def run_readout(readout, tf_inputs: list[dict], prereg: dict, out_path: Path, seed: int = 0,
                batch_cells: int = 16, device: str | None = None) -> pd.DataFrame:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        done = {json.loads(l)["tf"] for l in out_path.read_text().splitlines() if l.strip()}
    with open(out_path, "a") as fh:
        for i, t in enumerate(tf_inputs):
            if t["tf"] in done:
                continue
            res = tf_target_specificity(readout, t["Xp"], t["Xc"], t["var_gene_idx"], t["targets"], t["nontargets"],
                                        t["tf_gene"], prereg, np.random.default_rng(seed + i),
                                        ids_p=t["rows"], ids_c=t["ctrl"] + 10**9, obs_p=t["obs_p"], obs_c=t["obs_c"],
                                        target_logfc=t["logfc"], batch_cells=batch_cells, device=device, seed=seed + i)
            res["tf"] = t["tf"]
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            log.info("%s %s hit=%s sig=%s self=%s", readout.name, t["tf"], res["hit"],
                     res.get("n_significant"), res.get("n_self_driven"))
    return load_results(out_path)


def load_results(path: Path) -> pd.DataFrame:
    return pd.DataFrame([json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()])


def hit_rate(df: pd.DataFrame, alpha: float = 0.05) -> dict:
    ok = df[df["status"] == "ok"]
    k, n = int(ok["hit"].sum()), len(ok)
    p, lo, hi = wilson_interval(k, n, alpha)
    direction = [r.get("excess") for r in ok.get("direction", pd.Series(dtype=object)).dropna() if isinstance(r, dict) and "excess" in r]
    return {"hits": k, "n": n, "rate": p, "lower": lo, "upper": hi,
            "direction_excess_mean": float(np.mean(direction)) if direction else float("nan")}


def beats_baseline(model_df: pd.DataFrame, base_df: pd.DataFrame, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Paired over TFs: hit(model) - hit(baseline); lower CI bound must exceed 0."""
    m = model_df[model_df.status == "ok"].set_index("tf")["hit"].astype(float)
    b = base_df[base_df.status == "ok"].set_index("tf")["hit"].astype(float)
    common = m.index.intersection(b.index)
    diff = (m.loc[common] - b.loc[common]).to_numpy()
    r = bootstrap_diff(diff, [], n_boot=n_boot, rng=np.random.default_rng(seed))
    r["beats"] = bool(r["lower"] > 0)
    r["n_tfs"] = int(len(common))
    return r


def h3_test(results: dict[str, pd.DataFrame], groups: dict, min_gap_pp: float = 5.0, n_boot: int = 10_000,
            seed: int = 0) -> dict:
    """Pooled protein-token models vs count/rank models; unit = (model, TF)."""
    def pool(names):
        """Readout results whose name starts with a model config name (e.g. 'uce33'
        matches 'uce33_L24'); random-init twins and baselines are excluded."""
        v = []
        for key, d in results.items():
            if key.endswith("_rand") or not any(key == n or key.startswith(n + "_") for n in names):
                continue
            v.extend(d[d.status == "ok"]["hit"].astype(float).tolist())
        return np.asarray(v)

    a, b = pool(groups["protein"]), pool(groups["count_rank"])
    r = bootstrap_diff(a, b, n_boot=n_boot, rng=np.random.default_rng(seed))
    r["gap_pp"] = 100 * r["estimate"]
    r["rejected"] = bool(r["gap_pp"] < min_gap_pp)
    return r


def replication_status(primary_hits: pd.Series, replications: dict[str, pd.DataFrame], min_passing: int = 2) -> pd.DataFrame:
    """A TF-level result counts only if it holds in >= ``min_passing`` of the
    replication settings (RPE1, DoRothEA, ChIP-Atlas)."""
    rows = []
    for tf, hit in primary_hits.items():
        reps = {k: bool(v.set_index("tf")["hit"].get(tf, False)) for k, v in replications.items()}
        rows.append({"tf": tf, "primary": bool(hit), **reps,
                     "replicated": bool(hit) and sum(reps.values()) >= min_passing})
    return pd.DataFrame(rows)


def h2_decision(rates: dict[str, dict], reference: Sequence[str], threshold: float = 0.10) -> dict:
    ref_upper = max(rates[r]["upper"] for r in reference if r in rates) if any(r in rates for r in reference) else np.nan
    exceed = {m: r for m, r in rates.items() if m not in reference and r["lower"] > ref_upper}
    return {"reference_upper": ref_upper, "rejected": bool(exceed), "models_exceeding": sorted(exceed),
            "all_below_threshold": all(r["rate"] <= threshold for r in rates.values())}
