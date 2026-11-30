"""Train the small Geneformer-style model (models/toy.py) with masked-gene
prediction on rank-encoded cells. Checkpointed (Barkla pre-emption safe)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ...data.genes import GeneIndex
from ...models.toy import MASK, N_SPECIAL, PAD, ToyAdapter, ToyGeneformer
from ...utils.checkpoint import Checkpointer, atomic_torch_save
from ...utils.log import get_logger

log = get_logger("scfm.toy")


def nonzero_medians(X: np.ndarray) -> np.ndarray:
    tot = X.sum(1, keepdims=True)
    tot[tot == 0] = 1
    Xn = X / tot * 1e4
    med = np.array([np.median(c[c > 0]) if (c > 0).any() else 1.0 for c in Xn.T])
    return med


def train_toy(X: np.ndarray, out: Path, d_model: int = 128, n_layers: int = 6, n_heads: int = 4,
              max_len: int = 512, epochs: int = 10, batch_size: int = 64, lr: float = 5e-4,
              mask_prob: float = 0.15, seed: int = 0, device: str | None = None,
              checkpoint_minutes: float = 20.0) -> ToyAdapter:
    out = Path(out)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    n_genes = X.shape[1]
    genes = GeneIndex.synthetic(n_genes)
    med = nonzero_medians(X)
    arch = dict(n_genes=n_genes, d_model=d_model, n_layers=n_layers, n_heads=n_heads, max_len=max_len)
    model = ToyGeneformer(**arch).to(dev)
    ad = ToyAdapter({"max_len": max_len}, genes, str(dev), model=model, medians=med)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    ck = Checkpointer(out.with_suffix(".state.pt"), every_minutes=checkpoint_minutes)
    st = ck.load()
    start = 0
    if st:
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); start = st["epoch"]
    rng = np.random.default_rng(seed)
    ids_all = ad.tokenize(X, np.arange(n_genes), np.arange(len(X)), rng).inputs["ids"]
    steps_total = epochs * int(np.ceil(len(X) / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(steps_total, 1))
    for _ in range(start * int(np.ceil(len(X) / batch_size))):
        sched.step()
    for ep in range(start, epochs):
        model.train()
        perm = torch.randperm(len(X))
        tot_loss, nb = 0.0, 0
        for s in range(0, len(X), batch_size):
            ids = ids_all[perm[s:s + batch_size]].to(dev)
            is_gene = ids >= N_SPECIAL
            m = (torch.rand(ids.shape, device=dev) < mask_prob) & is_gene
            inp = ids.masked_fill(m, MASK)
            logits = model(inp)["logits"]
            loss = F.cross_entropy(logits[m], ids[m]) if m.any() else logits.sum() * 0
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot_loss += loss.item(); nb += 1
        log.info("toy epoch %d loss %.4f", ep, tot_loss / max(nb, 1))
        ck.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1})
    model.eval()
    atomic_torch_save({"arch": arch, "state_dict": model.state_dict(), "medians": med}, out)
    return ad


