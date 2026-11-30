"""3c. TranscriptFormer: cross-species features and causal order (H5).

* ortholog co-activation: for one-to-one human-mouse orthologs in matched cell
  types, correlate each gene's feature-activation profile (features x cell
  types) between species; compare with non-orthologous pairs matched on frozen
  protein-embedding similarity and expression. Conservation counts only if it
  exceeds what input similarity predicts (ortholog advantage over the matched
  pairs, bootstrap CI).
* causal order. NOTE: the attention mask is causal, so a TF placed *after* a
  target cannot influence the target's position by construction; the literal
  "before vs after" comparison is therefore trivially directional. We test the
  non-trivial version: influence(TF -> target) with TF earlier versus
  influence(target -> TF) with the target earlier, where influence is the
  change in the later gene's features when the earlier gene is removed. A
  directed model shows influence(TF->target) > influence(target->TF) for
  Perturb-seq-supported pairs beyond matched non-regulatory pairs; a
  co-expression model is symmetric.
* generative TF-gene prompting validated against K562 Perturb-seq (not
  STRING): in-silico TF down-scaling vs measured changes (exp2.insilico).
"""

from __future__ import annotations

import numpy as np
import torch

from ...stats import bootstrap_diff


def profile_correlation(prof_h: np.ndarray, prof_m: np.ndarray) -> float:
    a, b = prof_h.ravel(), prof_m.ravel()
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def ortholog_conservation(profiles_h: dict, profiles_m: dict, orth_pairs, control_pairs, n_boot=10_000) -> dict:
    o = [profile_correlation(profiles_h[h], profiles_m[m]) for h, m in orth_pairs if h in profiles_h and m in profiles_m]
    c = [profile_correlation(profiles_h[h], profiles_m[m]) for h, m in control_pairs if h in profiles_h and m in profiles_m]
    r = bootstrap_diff(o, c, n_boot=n_boot)
    r.update({"orth_mean": float(np.mean(o)) if o else np.nan, "control_mean": float(np.mean(c)) if c else np.nan,
              "n_orth": len(o), "n_control": len(c), "passes": bool(r["lower"] > 0)})
    return r


def matched_control_pairs(orth_pairs, prot_sim_fn, expr_h: dict, expr_m: dict, candidates_m, rng, n_bins: int = 10):
    """For each ortholog pair (h, m), pick a non-orthologous mouse gene m' with
    protein similarity to h and expression in the same bins as (h, m)."""
    sims = {(h, m): prot_sim_fn(h, m) for h, m in orth_pairs}
    out = []
    cand = list(candidates_m)
    for h, m in orth_pairs:
        target_sim, target_e = sims[(h, m)], expr_m.get(m, 0.0)
        pool = rng.choice(cand, size=min(500, len(cand)), replace=False)
        best, bd = None, np.inf
        for mp in pool:
            if mp == m:
                continue
            d = abs(prot_sim_fn(h, mp) - target_sim) + abs(expr_m.get(mp, 0.0) - target_e)
            if d < bd:
                best, bd = mp, d
        if best is not None:
            out.append((h, best))
    return out


@torch.no_grad()
def influence(readout_fn, X_row: np.ndarray, var_gene_idx, earlier: int, later: int, base_order: np.ndarray) -> float:
    """Change in ``later``'s features when ``earlier`` (placed before it) is
    removed. ``readout_fn(X, order) -> (genes_of_interest...)`` returns the
    feature vector at ``later``'s position."""
    col = {int(g): j for j, g in enumerate(var_gene_idx)}
    e, l = col[earlier], col[later]
    others = [c for c in base_order if c not in (e, l)]
    order_with = np.array([e, l] + others)
    order_without = np.array([l] + others)
    f_with = readout_fn(X_row, order_with, later)
    f_without = readout_fn(X_row, order_without, later)
    return float(np.abs(f_with - f_without).sum())


def order_asymmetry(readout_fn, cells, var_gene_idx, pairs, base_orders) -> list[dict]:
    rows = []
    for tf, tg in pairs:
        a, b = [], []
        for X_row, bo in zip(cells, base_orders):
            a.append(influence(readout_fn, X_row, var_gene_idx, tf, tg, bo))
            b.append(influence(readout_fn, X_row, var_gene_idx, tg, tf, bo))
        rows.append({"tf": tf, "target": tg, "tf_to_target": float(np.mean(a)), "target_to_tf": float(np.mean(b)),
                     "asymmetry": float(np.mean(a) - np.mean(b))})
    return rows
