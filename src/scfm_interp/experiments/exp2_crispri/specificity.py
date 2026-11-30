"""The target-specificity test for one (readout, TF).

Procedure (plan, Experiment 2; parameters in configs/prereg.yaml):
1. perturbed cells and matched non-targeting controls (same batch, same n, same
   depth distribution) are passed through the readout;
2. at the token positions of each target gene, the change in each feature
   (perturbed minus control) is a standardised effect size d[g, f];
3. the same for matched non-target genes (expression decile, annotation degree,
   gene length, GC; not DE in this knockdown; not a known target);
4. a feature is target-specific if mean |d| over targets exceeds mean |d| over
   non-targets: label-permutation test (10,000 shuffles, adaptively extended
   for features near the BH boundary - see stats.permutation), BH at 5% FDR
   across the features that pass a label-independent activity filter;
5. features driven by the TF's own token are excluded: the test is repeated with
   the TF removed from the inputs of both groups, and a feature is dropped if
   its statistic falls below ``retain_fraction`` of the original or it loses
   nominal significance;
6. the TF is a hit if at least one feature survives.

Direction (for hits): share of targets where sign(d) of the surviving feature
matches sign(logFC) of the target, minus the agreement expected from the two
marginal sign rates (the plan's "after correcting for the overall sign bias").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

from ...stats import benjamini_hochberg
from ...stats.permutation import adaptive_permutation_test_torch, label_permutation_test_torch


@dataclass
class MomentAccumulator:
    """NaN-aware running sums per (gene, feature)."""

    G: int
    F: int
    device: str = "cpu"
    n: torch.Tensor = field(init=False)
    s1: torch.Tensor = field(init=False)
    s2: torch.Tensor = field(init=False)
    nz: torch.Tensor = field(init=False)

    def __post_init__(self):
        z = lambda: torch.zeros(self.G, self.F, dtype=torch.float64, device=self.device)
        self.n, self.s1, self.s2, self.nz = z(), z(), z(), z()

    def add(self, v: torch.Tensor) -> None:  # (B, G, F)
        v = v.to(self.device, torch.float64)
        ok = ~torch.isnan(v)
        v0 = torch.where(ok, v, torch.zeros_like(v))
        self.n += ok.sum(0)
        self.s1 += v0.sum(0)
        self.s2 += (v0 * v0).sum(0)
        self.nz += (v0 != 0).sum(0)

    def moments(self):
        n = self.n.clamp_min(1)
        m = self.s1 / n
        var = (self.s2 / n - m * m).clamp_min(0) * n / (n - 1).clamp_min(1)
        return self.n, m, var


def standardised_effects(acc_p: MomentAccumulator, acc_c: MomentAccumulator, min_cells: int):
    n_p, m_p, v_p = acc_p.moments()
    n_c, m_c, v_c = acc_c.moments()
    sd = ((v_p + v_c) / 2).sqrt()
    d = (m_p - m_c) / sd
    d = torch.where(sd > 1e-12, d, torch.zeros_like(d))
    # a gene's presence count is identical across features (NaN = no token)
    gene_ok = (n_p[:, 0] >= min_cells) & (n_c[:, 0] >= min_cells)
    return d, gene_ok


def accumulate(readout, X, var_gene_idx, cell_ids, obs, genes, rng, batch_cells: int,
               drop_genes: Sequence[int] = (), device: str = "cpu") -> MomentAccumulator:
    acc = MomentAccumulator(len(genes), readout.n_features, device)
    for s in range(0, len(X), batch_cells):
        o = None if obs is None else obs.iloc[s:s + batch_cells]
        v = readout.gene_features(X[s:s + batch_cells], var_gene_idx, cell_ids[s:s + batch_cells], o,
                                  genes, rng, drop_genes=drop_genes)
        acc.add(v)
    return acc


def tf_target_specificity(readout, Xp, Xc, var_gene_idx, targets: Sequence[int], nontargets: Sequence[int],
                          tf_gene: int | None, prereg: dict, rng: np.random.Generator,
                          ids_p=None, ids_c=None, obs_p=None, obs_c=None, target_logfc: dict | None = None,
                          batch_cells: int = 16, device: str | None = None, seed: int = 0) -> dict:
    cfg = prereg["experiment2"]
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    genes = list(map(int, targets)) + list(map(int, nontargets))
    is_t = np.r_[np.ones(len(targets), bool), np.zeros(len(nontargets), bool)]
    ids_p = np.arange(len(Xp)) if ids_p is None else ids_p
    ids_c = np.arange(len(Xc)) + 10**9 if ids_c is None else ids_c
    seed_p, seed_c = int(rng.integers(2**31)), int(rng.integers(2**31))

    def run(drop):
        ap = accumulate(readout, Xp, var_gene_idx, ids_p, obs_p, genes, np.random.default_rng(seed_p),
                        batch_cells, drop, dev)
        ac = accumulate(readout, Xc, var_gene_idx, ids_c, obs_c, genes, np.random.default_rng(seed_c),
                        batch_cells, drop, dev)
        d, ok = standardised_effects(ap, ac, cfg["min_cells_per_gene"])
        # label-independent activity: share of (cell, gene) entries where the feature fires,
        # pooled over targets AND non-targets and both groups (independent filtering)
        okm = ok[:, None].to(ap.n.dtype)
        activity = ((ap.nz + ac.nz) * okm).sum(0) / ((ap.n + ac.n) * okm).sum(0).clamp_min(1)
        return d, ok, activity

    d, ok, activity = run(())
    ok = ok.cpu().numpy()
    if is_t[ok].sum() < 2 or (~is_t[ok]).sum() < 2:
        return {"readout": readout.name, "status": "insufficient_genes", "hit": False,
                "n_targets": int(is_t[ok].sum()), "n_nontargets": int((~is_t[ok]).sum())}
    min_act = cfg.get("feature_filter", {}).get("min_activity", 0.0)
    tested = np.flatnonzero(activity.cpu().numpy() >= min_act)
    if len(tested) == 0:
        return {"readout": readout.name, "status": "no_active_features", "hit": False}
    E = d.abs()[torch.from_numpy(ok).to(d.device)][:, torch.from_numpy(tested).to(d.device)]
    lab = is_t[ok]
    perm = cfg["permutation"]
    if perm.get("adaptive", False):
        res = adaptive_permutation_test_torch(E.cpu().numpy(), lab, n_perm=perm["n_perm"],
                                              n_perm_max=perm["n_perm_max"], n_tests=len(tested),
                                              q=cfg["multiple_testing"]["q"], seed=seed, device=dev)
    else:
        res = label_permutation_test_torch(E, lab, n_perm=perm["n_perm"], seed=seed, device=dev)
    rej, q = benjamini_hochberg(res["pvalue"], cfg["multiple_testing"]["q"])
    sig_local = np.flatnonzero(rej)
    sig = tested[sig_local]
    kept, self_driven = sig, np.array([], int)
    if len(sig) and tf_gene is not None and cfg["tf_self_token"]:
        d2, ok2, _ = run([tf_gene])
        both = ok & ok2.cpu().numpy()
        E2 = d2.abs()[torch.from_numpy(both).to(d2.device)][:, torch.from_numpy(sig).to(d2.device)]
        res2 = label_permutation_test_torch(E2, is_t[both], n_perm=perm["n_perm"], seed=seed + 1, device=dev)
        frac = res2["statistic"] / np.maximum(res["statistic"][sig_local], 1e-12)
        st = cfg["tf_self_token"]
        drop = (frac < st["retain_fraction"]) | (res2["pvalue"] >= st["alpha"])
        kept, self_driven = sig[~drop], sig[drop]
    out = {"readout": readout.name, "status": "ok", "hit": bool(len(kept) > 0),
           "n_targets": int(lab.sum()), "n_nontargets": int((~lab).sum()),
           "n_tested_features": int(len(tested)), "n_significant": int(len(sig)),
           "n_self_driven": int(len(self_driven)), "features": kept.tolist(),
           "min_p": float(np.min(res["pvalue"])), "min_q": float(np.nanmin(q)) if len(q) else 1.0,
           "max_perms": int(np.max(res["n_perm"])),
           "best_feature": int(tested[np.argmax(res["statistic"])]), "best_stat": float(np.max(res["statistic"]))}
    if target_logfc is not None and len(kept):
        out["direction"] = direction_agreement(d.cpu().numpy(), genes, ok, is_t, kept, target_logfc)
    return out


def direction_agreement(d: np.ndarray, genes, ok, is_t, features, target_logfc: dict) -> dict:
    """Sign agreement of hit features with measured target regulation, minus
    the agreement expected under independent marginal sign rates."""
    rows = [i for i, g in enumerate(genes) if ok[i] and is_t[i] and g in target_logfc and target_logfc[g] != 0]
    if not rows:
        return {"n": 0}
    s_t = np.sign([target_logfc[genes[i]] for i in rows])
    best = None
    for f in features:
        s_f = np.sign(d[rows, f])
        nz = s_f != 0
        if nz.sum() == 0:
            continue
        agree = float((s_f[nz] == s_t[nz]).mean())
        p_f, p_t = (s_f[nz] > 0).mean(), (s_t[nz] > 0).mean()
        expected = p_f * p_t + (1 - p_f) * (1 - p_t)
        rec = {"feature": int(f), "agreement": agree, "expected": float(expected),
               "excess": agree - float(expected), "n": int(nz.sum())}
        if best is None or rec["excess"] > best["excess"]:
            best = rec
    return best or {"n": 0}
