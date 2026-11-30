"""Robustness requirements for any reported effect (Experiment 4 table).

factor              range                     requirement
SAE seed            3 seeds                   holds in >= 2 of 3
SAE size/sparsity   4x-16x, k 16-64           direction unchanged
layer               early, middle, late       reported per layer (no post-hoc pick)
cell sampling       3 bootstrap draws         interval reported
ground truth        TRRUST, DoRothEA, ChIP    holds in >= 2 of 3
cell line           K562, RPE1                holds in both, or difference explained
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def holds_in(results: dict[str, bool], min_true: int) -> dict:
    n = sum(bool(v) for v in results.values())
    return {"n_true": n, "of": len(results), "holds": n >= min_true}


def direction_unchanged(effects: dict[str, float]) -> dict:
    signs = {k: np.sign(v) for k, v in effects.items() if not np.isnan(v)}
    return {"signs": signs, "holds": len(set(signs.values()) - {0}) <= 1}


def robustness_table(effect_name: str, by_seed: dict, by_size: dict, by_layer: dict, by_boot: list,
                     by_gt: dict, by_line: dict) -> pd.DataFrame:
    rows = [
        {"factor": "SAE seed", "requirement": ">= 2 of 3", **holds_in(by_seed, 2)},
        {"factor": "SAE size and sparsity", "requirement": "direction unchanged", **direction_unchanged(by_size)},
        {"factor": "layer", "requirement": "reported per layer", "values": by_layer, "holds": True},
        {"factor": "cell sampling", "requirement": "interval reported",
         "values": [float(np.quantile(by_boot, 0.025)), float(np.quantile(by_boot, 0.975))] if by_boot else None,
         "holds": bool(by_boot)},
        {"factor": "ground truth", "requirement": ">= 2 of 3", **holds_in(by_gt, 2)},
        {"factor": "cell line", "requirement": "holds in both or explained", **holds_in(by_line, len(by_line))},
    ]
    df = pd.DataFrame(rows)
    df.insert(0, "effect", effect_name)
    return df
