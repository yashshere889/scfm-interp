"""Activation extraction.

Plan (shared pipeline step 2): ~2M Census cells, ~50 random tokens per cell ->
~100M token activations per layer, streamed into SAE training, plus a 10M-token
float16 cache per layer kept for analysis.

* :func:`stream_activations` yields (n, d) float16 batches for one layer from a
  model running over a cell source - feed it to ``ShuffleBuffer`` ->
  ``MultiSAETrainer`` (no 100M-token file is ever written).
* :func:`extract_to_cache` writes the analysis cache for several layers at
  once (one model forward per cell batch), with per-token metadata
  (cell id, shared gene id, position) and a storage-budget check before start.

Layer choice (``resolve_layers``): "all" or "early_mid_late_probe" (early,
middle and late layers plus the layer whose mean-pooled activations give the
best cell-type linear probe, computed by :func:`probe_best_layer`).
"""

from __future__ import annotations

from typing import Iterable, Iterator, Sequence

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from ..models.base import ModelAdapter
from ..paths import Paths, check_budget, estimate_cache_bytes
from ..utils.log import get_logger
from ..utils.shards import ShardWriter

log = get_logger("scfm.activations")


def resolve_layers(spec, n_layers: int, probe_best: int | None = None) -> list[int]:
    if spec == "all":
        return list(range(n_layers))
    if isinstance(spec, (list, tuple)):
        return sorted({int(x) % n_layers for x in spec})
    if spec == "early_mid_late_probe":
        early = max(0, int(round((n_layers - 1) * 0.15)))
        mid = int(round((n_layers - 1) / 2))
        late = n_layers - 1
        out = {early, mid, late}
        if probe_best is not None:
            out.add(int(probe_best))
        return sorted(out)
    raise ValueError(f"unknown layer spec {spec!r}")


@torch.no_grad()
def mean_pooled_layers(adapter: ModelAdapter, source: Iterable, layers: Sequence[int],
                       max_cells: int, rng: np.random.Generator) -> tuple[dict, np.ndarray, list]:
    """Mean over valid positions per cell, for each layer (probe / ERS / RSA inputs)."""
    pooled = {l: [] for l in layers}
    cells, obs_rows = [], []
    n = 0
    for X, var_idx, cell_ids, obs in source:
        batch = adapter.tokenize(X, var_idx, cell_ids, rng, obs=obs)
        acts = adapter.forward(batch, layers=layers)["acts"]
        valid = torch.from_numpy(batch.valid)
        for l in layers:
            h = acts[l].float().cpu()
            m = valid.to(h.device)[..., None].float()
            pooled[l].append(((h * m).sum(1) / m.sum(1).clamp_min(1)).numpy())
        cells.append(batch.cell_ids)
        if obs is not None:
            obs_rows.append(obs)
        n += batch.n_cells
        if n >= max_cells:
            break
    return {l: np.concatenate(v) for l, v in pooled.items()}, np.concatenate(cells), obs_rows


def probe_best_layer(pooled: dict, labels: np.ndarray, cv: int = 3, seed: int = 0) -> tuple[int, dict]:
    scores = {}
    for l, x in pooled.items():
        clf = LogisticRegression(max_iter=2000, C=1.0)
        scores[l] = float(np.mean(cross_val_score(clf, x, labels, cv=cv)))
    best = max(scores, key=scores.get)
    return best, scores


@torch.no_grad()
def stream_activations(adapter: ModelAdapter, source: Iterable, layer: int, n_per_cell: int,
                       rng: np.random.Generator, max_tokens: int | None = None) -> Iterator[np.ndarray]:
    produced = 0
    for X, var_idx, cell_ids, obs in source:
        batch = adapter.tokenize(X, var_idx, cell_ids, rng, obs=obs)
        h = adapter.forward(batch, layers=[layer])["acts"][layer]
        rows, cols = adapter.sample_positions(batch, n_per_cell, rng)
        if len(rows) == 0:
            continue
        out = h[torch.from_numpy(rows).to(h.device), torch.from_numpy(cols).to(h.device)]
        out = out.to(torch.float16).cpu().numpy()
        if max_tokens is not None:
            out = out[: max_tokens - produced]
        produced += len(out)
        yield out
        if max_tokens is not None and produced >= max_tokens:
            return


@torch.no_grad()
def extract_to_cache(adapter: ModelAdapter, source: Iterable, layers: Sequence[int], paths: Paths,
                     model_name: str, n_per_cell: int, max_tokens: int, rng: np.random.Generator,
                     shard_tokens: int = 1_000_000) -> dict:
    need = sum(estimate_cache_bytes(max_tokens, adapter.d_model) for _ in layers)
    check_budget(paths, paths.activation_cache, need)
    writers = {l: ShardWriter(paths.activation_dir(model_name, l), adapter.d_model,
                              shard_tokens=shard_tokens, max_tokens=max_tokens) for l in layers}
    if all(w.full for w in writers.values()):
        log.info("cache already complete for %s layers %s", model_name, list(layers))
        return {l: w.n_written for l, w in writers.items()}
    n_cells = 0
    for X, var_idx, cell_ids, obs in source:
        batch = adapter.tokenize(X, var_idx, cell_ids, rng, obs=obs)
        acts = adapter.forward(batch, layers=layers)["acts"]
        rows, cols = adapter.sample_positions(batch, n_per_cell, rng)
        if len(rows) == 0:
            continue
        r_t, c_t = torch.from_numpy(rows), torch.from_numpy(cols)
        meta = {"cell": batch.cell_ids[rows], "gene": batch.gene_idx[rows, cols], "pos": cols}
        for l in layers:
            h = acts[l]
            writers[l].add(h[r_t.to(h.device), c_t.to(h.device)].to(torch.float16).cpu().numpy(), meta)
        n_cells += batch.n_cells
        if all(w.full for w in writers.values()):
            break
    for w in writers.values():
        w.close()
    log.info("cached %s for %d cells", {l: w.n_written for l, w in writers.items()}, n_cells)
    return {l: w.n_written for l, w in writers.items()}
