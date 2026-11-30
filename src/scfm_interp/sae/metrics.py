"""SAE quality metrics required by the plan (shared pipeline step 5).

* variance explained (1 - FVU) on held-out activations
* dead-feature fraction (no activation in the evaluation sample)
* L0 (mean active features per token)
* Embedding Recovery Score (ERS, after Pedrocchi et al.): splice the SAE
  reconstruction into the model at its layer, recompute the model's cell
  embedding and compare it with the original embedding, normalised by the
  damage done by mean-ablating the layer:

      ERS = (sim(e_rec, e) - sim(e_abl, e)) / (1 - sim(e_abl, e))

  with sim = mean cosine similarity over cells. ERS = 1 means the
  reconstruction preserves the embedding exactly, 0 means it is no better than
  replacing the layer by its mean. The plan uses ERS rather than "loss
  recovered", which failed on these models in the ETH study.
  NOTE: this is our operationalisation of ERS from the paper's description;
  check it against the ETH codebase before the Month-1 pilot is frozen.
* cell-type probe retention: accuracy of a linear probe trained on original
  (mean-pooled) activations and evaluated on reconstructed activations, divided
  by its accuracy on originals; the plan requires >= 0.95.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from .model import SparseAutoencoder


@torch.no_grad()
def reconstruction_metrics(sae: SparseAutoencoder, x: np.ndarray | torch.Tensor,
                           batch_size: int = 8192) -> dict:
    sae.eval()
    dev = next(sae.parameters()).device
    x = torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x)
    sse = sst = 0.0
    l0 = 0.0
    fired = torch.zeros(sae.cfg.n_features, dtype=torch.bool, device=dev)
    mean = x.float().mean(0).to(dev)
    for s in range(0, len(x), batch_size):
        xb = x[s:s + batch_size].to(dev).float()
        x_hat, h = sae(xb)
        sse += (xb - x_hat).pow(2).sum().item()
        sst += (xb - mean).pow(2).sum().item()
        l0 += (h > 0).sum().item()
        fired |= (h > 0).any(0)
    n = len(x)
    return {"variance_explained": 1 - sse / max(sst, 1e-12),
            "dead_fraction": 1 - fired.float().mean().item(),
            "l0": l0 / max(n, 1), "n_tokens": n}


def embedding_recovery_score(e_orig: np.ndarray, e_rec: np.ndarray, e_abl: np.ndarray) -> dict:
    def cos(a, b):
        a = a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-12)
        b = b / np.linalg.norm(b, axis=1, keepdims=True).clip(1e-12)
        return float((a * b).sum(1).mean())

    s_rec, s_abl = cos(e_rec, e_orig), cos(e_abl, e_orig)
    ers = (s_rec - s_abl) / max(1e-12, 1 - s_abl)
    return {"ers": ers, "cos_rec": s_rec, "cos_ablate": s_abl}


def compute_ers_with_adapter(adapter, batch, layer: int, sae: SparseAutoencoder) -> dict:
    """Run the adapter three times: clean, SAE-spliced, mean-ablated."""
    dev = next(sae.parameters()).device

    def splice(h: torch.Tensor) -> torch.Tensor:
        shp = h.shape
        flat = h.reshape(-1, shp[-1]).to(dev).float()
        rec = sae(flat)[0]
        return rec.reshape(shp).to(h.dtype).to(h.device)

    def ablate(h: torch.Tensor) -> torch.Tensor:
        return sae.mu.to(h.device, h.dtype).expand_as(h).clone()

    e = adapter.cell_embedding(batch)
    e_rec = adapter.cell_embedding(batch, patch={layer: splice})
    e_abl = adapter.cell_embedding(batch, patch={layer: ablate})
    return embedding_recovery_score(_np(e), _np(e_rec), _np(e_abl))


def _np(x):
    return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def probe_retention(x_orig: np.ndarray, x_rec: np.ndarray, labels: np.ndarray,
                    seed: int = 0, max_iter: int = 2000) -> dict:
    """Cell-type probe trained on originals, evaluated on originals vs reconstructions."""
    labels = np.asarray(labels)
    idx = np.arange(len(labels))
    strat = labels if min(np.unique(labels, return_counts=True)[1]) >= 2 else None
    tr, te = train_test_split(idx, test_size=0.3, random_state=seed, stratify=strat)
    clf = LogisticRegression(max_iter=max_iter, C=1.0)
    clf.fit(x_orig[tr], labels[tr])
    acc_o = clf.score(x_orig[te], labels[te])
    acc_r = clf.score(x_rec[te], labels[te])
    return {"acc_orig": acc_o, "acc_rec": acc_r, "retention": acc_r / max(acc_o, 1e-12)}


@torch.no_grad()
def encode_all(sae: SparseAutoencoder, x, batch_size: int = 8192, to_sparse: bool = False):
    sae.eval()
    dev = next(sae.parameters()).device
    out = []
    for s in range(0, len(x), batch_size):
        xb = torch.as_tensor(np.asarray(x[s:s + batch_size])).to(dev).float()
        h = sae.encode(xb).cpu()
        out.append(h.to_sparse() if to_sparse else h.numpy().astype(np.float32))
    if to_sparse:
        return torch.cat(out)
    return np.concatenate(out) if out else np.zeros((0, sae.cfg.n_features), np.float32)
