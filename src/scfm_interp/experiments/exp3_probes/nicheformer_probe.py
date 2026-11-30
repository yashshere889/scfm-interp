"""3b. Nicheformer: niche signal beyond composition (H4) and causal versions of
the paper's descriptive attention findings.

* niche_beyond_composition: predict niche label (and neighbourhood
  composition) from (a) own cell type only, (b) Nicheformer embedding,
  (c) scVI latent, (d) PCA, with grouped cross-validation over tissue sections
  (held-out sections). The niche claim holds only if (b) beats all of a, c, d.
* context_token_dependence: swap modality (spatial <-> dissociated) and assay
  tokens on the same cells; compare the shift in niche predictions with the
  shift produced by a real change of neighbourhood.
* head ablation: groups of heads (high-expression-favouring heads; off-diagonal
  "co-expression" heads) are zeroed via models.attention.explicit_attention;
  report niche-probe loss and masked-gene loss.
* sex-dimorphic attention replication: attention differences (male vs female)
  for curated dimorphic genes vs 1,000 expression-matched random gene sets,
  equal cell counts; then mean-difference patching of layers 9-10
  (female + (mean_male - mean_female)) and test whether a sex classifier flips.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

from ...models.attention import explicit_attention


def grouped_cv_score(X, y, groups, classification: bool = True, n_splits: int = 3) -> float:
    gkf = GroupKFold(n_splits=min(n_splits, len(np.unique(groups))))
    scores = []
    for tr, te in gkf.split(X, y, groups):
        if classification:
            m = LogisticRegression(max_iter=3000).fit(X[tr], y[tr])
            scores.append(float((m.predict(X[te]) == y[te]).mean()))
        else:
            m = Ridge(alpha=1.0).fit(X[tr], y[tr])
            r = y[te] - m.predict(X[te])
            scores.append(float(1 - (r ** 2).sum() / ((y[te] - y[te].mean(0)) ** 2).sum()))
    return float(np.mean(scores))


def niche_beyond_composition(embedding, scvi_latent, Xlog, cell_types, niche, composition, sections,
                             n_pcs: int = 50) -> dict:
    own = np.eye(len(np.unique(cell_types)))[np.unique(cell_types, return_inverse=True)[1]]
    pca = PCA(n_components=min(n_pcs, Xlog.shape[1] - 1)).fit_transform(Xlog)
    inputs = {"own_type": own, "nicheformer": embedding, "scvi": scvi_latent, "pca": pca}
    res = {"niche_acc": {k: grouped_cv_score(v, niche, sections, True) for k, v in inputs.items() if v is not None},
           "composition_r2": {k: grouped_cv_score(v, composition, sections, False) for k, v in inputs.items() if v is not None}}
    others = [v for k, v in res["niche_acc"].items() if k != "nicheformer"]
    res["passes"] = bool(res["niche_acc"]["nicheformer"] > max(others))
    return res


@torch.no_grad()
def context_token_dependence(adapter, batch, niche_clf, real_shift_batch=None) -> dict:
    base = adapter.cell_embedding(batch).cpu().numpy()
    p0 = niche_clf.predict_proba(base)
    out = {}
    for key, val in (("modality", "spatial"), ("modality", "dissociated")):
        b2 = adapter.swap_context(batch, **{key: val})
        p = niche_clf.predict_proba(adapter.cell_embedding(b2).cpu().numpy())
        out[f"{key}={val}"] = float(np.abs(p - p0).sum(1).mean() / 2)  # total variation
    if real_shift_batch is not None:
        p = niche_clf.predict_proba(adapter.cell_embedding(real_shift_batch).cpu().numpy())
        out["real_neighbourhood_change"] = float(np.abs(p - p0).sum(1).mean() / 2)
    return out


@torch.no_grad()
def head_roles(adapter, batch, top_frac: float = 0.1) -> dict:
    """Per (layer, head): attention mass on the top-ranked (highest expressed)
    positions, and off-diagonal mass."""
    store: dict = {}
    with explicit_attention(adapter.model.encoder.layers, store=store):
        adapter.forward(batch)
    gene_pos = torch.from_numpy(batch.special == 0)
    L = gene_pos.shape[1]
    top = torch.zeros(L, dtype=torch.bool)
    top[3:3 + max(1, int((L - 3) * top_frac))] = True  # ranks are positions (sorted by expression)
    roles = {}
    for l, A in store.items():
        A = A.cpu()
        mass_top = (A[..., top].sum(-1) * gene_pos[:, None, :]).sum(-1) / gene_pos.sum(-1)[:, None]
        diag = torch.diagonal(A, dim1=-2, dim2=-1)
        off = 1 - (diag * gene_pos[:, None, :]).sum(-1) / gene_pos.sum(-1)[:, None]
        roles[l] = {"high_expr_mass": mass_top.mean(0).tolist(), "off_diagonal": off.mean(0).tolist()}
    return roles


@torch.no_grad()
def ablate_heads(adapter, batch, head_masks: dict[int, torch.Tensor]):
    with explicit_attention(adapter.model.encoder.layers, head_masks=head_masks):
        emb = adapter.cell_embedding(batch)
        pred = adapter.predict_expression(batch)
    return emb, pred


def head_attention_scores(store_by_layer: dict, batch, gene_pair_score: dict) -> dict:
    """Correlate a head's attention between gene pairs with an external pair
    score (co-expression or K562 CRISPRi effect)."""
    out = {}
    gi = batch.gene_idx
    for l, A in store_by_layer.items():
        A = A.cpu().numpy()
        for h in range(A.shape[1]):
            xs, ys = [], []
            for b in range(A.shape[0]):
                pos = np.flatnonzero(batch.valid[b])
                for p in pos[:200]:
                    for q in pos[:200]:
                        key = (int(gi[b, p]), int(gi[b, q]))
                        if key in gene_pair_score:
                            xs.append(A[b, h, p, q]); ys.append(gene_pair_score[key])
            out[(l, h)] = float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 10 else float("nan")
    return out


def dimorphic_attention_difference(attn_male: np.ndarray, attn_female: np.ndarray, gene_sets: list[np.ndarray]) -> np.ndarray:
    """Max attention difference received by genes in each set (per set)."""
    d = np.abs(attn_male - attn_female)
    return np.array([d[s].max() if len(s) else np.nan for s in gene_sets])


@torch.no_grad()
def mean_difference_patch_flip(adapter, female_batch, male_mean: dict[int, torch.Tensor],
                               female_mean: dict[int, torch.Tensor], sex_clf) -> dict:
    base = sex_clf.predict(adapter.cell_embedding(female_batch).cpu().numpy())
    patch = {l: (lambda h, l=l: h + (male_mean[l] - female_mean[l]).to(h.device, h.dtype)) for l in male_mean}
    steered = sex_clf.predict(adapter.cell_embedding(female_batch, patch=patch).cpu().numpy())
    return {"flip_rate": float((steered != base).mean()), "n": int(len(base))}
