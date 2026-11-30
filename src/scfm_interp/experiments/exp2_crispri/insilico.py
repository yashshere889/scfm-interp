"""In-silico vs in-vivo: delete (or down-rank) the TF token in control cells and
correlate the model's predicted change across all genes with the measured
Perturb-seq change; compare with the co-expression baseline's correlation.

Readouts: ``predict_expression`` where the model has one; otherwise (rank
models without an expression head, e.g. Geneformer) the shift of each gene's
final-layer token embedding (1 - cosine), Geneformer's own in-silico
perturbation readout. That shift is unsigned, so it is correlated with
|measured logFC| and reported as such.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import stats


@torch.no_grad()
def predicted_change(adapter, Xc, var_gene_idx, cell_ids, tf_gene: int, rng, batch_cells: int = 16,
                     mode: str = "delete", factor: float = 0.3) -> tuple[np.ndarray, np.ndarray, bool]:
    """Mean predicted change per gene; returns (gene_idx, delta, signed)."""
    sums, counts, signed, gidx_ref = None, None, True, None
    for s in range(0, len(Xc), batch_cells):
        b = adapter.tokenize(Xc[s:s + batch_cells], var_gene_idx, cell_ids[s:s + batch_cells], rng)
        b2 = adapter.drop_genes(b, [tf_gene]) if mode == "delete" else adapter.scale_genes(b, [tf_gene], factor)
        try:
            p1, p2 = adapter.predict_expression(b), adapter.predict_expression(b2)
            if "gene_idx" not in p1:
                raise NotImplementedError
            g, d = np.asarray(p1["gene_idx"]), (p2["values"] - p1["values"]).float().mean(0).cpu().numpy()
        except NotImplementedError:
            signed = False
            last = adapter.n_layers - 1
            h1 = adapter.forward(b, layers=[last])["acts"][last].float().cpu().numpy()
            h2 = adapter.forward(b2, layers=[last])["acts"][last].float().cpu().numpy()
            g_all = np.unique(b.gene_idx[b.valid])
            d = np.zeros(len(g_all))
            for k, gg in enumerate(g_all):
                m1, m2 = (b.gene_idx == gg) & b.valid, (b2.gene_idx == gg) & b2.valid
                both = m1.any(1) & m2.any(1)
                if both.any():
                    e1 = np.stack([h1[i][m1[i]].mean(0) for i in np.flatnonzero(both)])
                    e2 = np.stack([h2[i][m2[i]].mean(0) for i in np.flatnonzero(both)])
                    cos = (e1 * e2).sum(1) / (np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1) + 1e-12)
                    d[k] = float(np.mean(1 - cos))
            g = g_all
        if sums is None:
            gidx_ref, sums, counts = g, np.zeros(len(g)), np.zeros(len(g))
        pos = {int(x): i for i, x in enumerate(gidx_ref)}
        for gg, dd in zip(g, d):
            i = pos.get(int(gg))
            if i is not None:
                sums[i] += dd
                counts[i] += 1
    return gidx_ref, sums / np.maximum(counts, 1), signed


def insilico_correlation(gidx, delta, signed: bool, measured_logfc: dict) -> dict:
    common = [(d, measured_logfc[int(g)]) for g, d in zip(gidx, delta) if int(g) in measured_logfc]
    if len(common) < 10:
        return {"n": len(common), "spearman": float("nan")}
    a, b = np.array(common).T
    if not signed:
        b = np.abs(b)
    r, p = stats.spearmanr(a, b)
    return {"n": len(common), "spearman": float(r), "p": float(p), "signed": signed}
