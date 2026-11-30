"""Real-model positive control: Geneformer fine-tuned on Perturb-seq.

TFs are split into fine-tuning and held-out sets (seeded). Geneformer V2 is
further trained with its masked-gene objective on perturbed + control cells of
the fine-tuning TFs only (Pershad et al. report perturbation-signal gains from
such fine-tuning). The target-specificity test is then run on the held-out TFs
for both the fine-tuned and the pretrained model, each with its own SAE
trained by the shared pipeline. PASS: the paired hit-rate difference
(fine-tuned - pretrained) over held-out TFs has a bootstrap CI above 0.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def split_tfs(tfs, frac_heldout: float = 0.5, seed: int = 0):
    rng = np.random.default_rng(seed)
    tfs = np.array(sorted(tfs))
    perm = rng.permutation(len(tfs))
    k = int(round(len(tfs) * frac_heldout))
    return sorted(tfs[perm[k:]]), sorted(tfs[perm[:k]])  # (finetune, heldout)


def finetune_geneformer(adapter, X, var_gene_idx, out_dir: Path, epochs: int = 2, lr: float = 5e-5,
                        batch_size: int = 8, mask_prob: float = 0.15, seed: int = 0):
    """Continue masked-gene training of ``adapter.model`` (BertForMaskedLM)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = adapter.model
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for ep in range(epochs):
        perm = rng.permutation(len(X))
        for s in range(0, len(X), batch_size):
            rows = perm[s:s + batch_size]
            b = adapter.tokenize(X[rows], var_gene_idx, rows, rng)
            ids = b.inputs["input_ids"].to(adapter.device)
            att = b.inputs["attention_mask"].to(adapter.device)
            gene = torch.from_numpy(b.valid).to(adapter.device)
            m = (torch.rand(ids.shape, device=ids.device) < mask_prob) & gene
            labels = torch.where(m, ids, torch.full_like(ids, -100))
            inp = ids.masked_fill(m, adapter.mask_id)
            loss = model(input_ids=inp, attention_mask=att, labels=labels).loss
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    return adapter
