"""Choose one SAE per layer and freeze the choice (pre-registration).

Rule (shared pipeline step 6, frozen before Experiment 2):
  1. keep configurations that pass the quality gates (probe retention >= 0.95,
     dead fraction <= max_dead);
  2. aggregate over seeds (mean metrics per (kind, expansion, k));
  3. compute the Pareto front of sparsity (lower L0 better) vs ERS (higher better);
  4. pick the knee: the front point with the largest perpendicular distance to
     the line joining the front's endpoints; ties -> smaller dictionary;
  5. use the seed with median ERS among that configuration's seeds.

``freeze_selection`` writes the choice with a hash of the inputs. Experiment 2
refuses to run unless a frozen selection exists and its hash matches
(``assert_frozen``) - this is the guard against the head-picking leak.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import config_hash


class SelectionNotFrozen(RuntimeError):
    pass


def pareto_front(df: pd.DataFrame, x: str = "l0", y: str = "ers") -> pd.DataFrame:
    """Rows not dominated (lower x and higher y is better)."""
    d = df.sort_values([x, y], ascending=[True, False]).reset_index(drop=True)
    keep, best_y = [], -np.inf
    for i, r in d.iterrows():
        if r[y] > best_y:
            keep.append(i)
            best_y = r[y]
    return d.loc[keep]


def knee_point(front: pd.DataFrame, x: str = "l0", y: str = "ers") -> pd.Series:
    if len(front) <= 2:
        return front.sort_values([y, "n_features"], ascending=[False, True]).iloc[0]
    xs = front[x].to_numpy(float)
    ys = front[y].to_numpy(float)
    xn = (xs - xs.min()) / max(np.ptp(xs), 1e-12)
    yn = (ys - ys.min()) / max(np.ptp(ys), 1e-12)
    p1, p2 = np.array([xn[0], yn[0]]), np.array([xn[-1], yn[-1]])
    v = p2 - p1
    dist = np.abs(v[0] * (yn - p1[1]) - v[1] * (xn - p1[0])) / max(np.linalg.norm(v), 1e-12)
    f = front.assign(_dist=dist).sort_values(["_dist", "n_features"], ascending=[False, True])
    return f.iloc[0]


def select_sae(metrics: pd.DataFrame, min_retention: float = 0.95, max_dead: float = 0.5) -> dict:
    """``metrics`` has one row per trained SAE with columns
    name, kind, expansion, k, seed, n_features, l0, ers, variance_explained,
    dead_fraction, probe_retention."""
    ok = metrics[(metrics["probe_retention"] >= min_retention) & (metrics["dead_fraction"] <= max_dead)]
    relaxed = False
    if ok.empty:
        ok, relaxed = metrics, True
    agg = (ok.groupby(["kind", "expansion", "k"], as_index=False)
             .agg(l0=("l0", "mean"), ers=("ers", "mean"), n_features=("n_features", "first"),
                  variance_explained=("variance_explained", "mean"), n_seeds=("seed", "nunique")))
    front = pareto_front(agg)
    knee = knee_point(front)
    seeds = ok[(ok.kind == knee.kind) & (ok.expansion == knee.expansion) & (ok.k == knee.k)].sort_values("ers")
    chosen = seeds.iloc[len(seeds) // 2]
    return {"chosen": chosen["name"], "kind": knee.kind, "expansion": int(knee.expansion), "k": int(knee.k),
            "seed": int(chosen["seed"]), "front": front.to_dict("records"),
            "quality_gates_relaxed": relaxed}


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


class PendingDecisions(RuntimeError):
    pass


def freeze_selection(selection: dict, metrics: pd.DataFrame, out: Path, prereg: dict) -> dict:
    pending = prereg.get("pending_decisions") or []
    if pending:
        raise PendingDecisions(
            f"pre-registration has unresolved decisions {pending}; resolve them in configs/prereg.yaml "
            "and docs/PREREGISTRATION.md before freezing (selection without --freeze still works)")
    out = Path(out)
    if out.exists():
        existing = json.loads(out.read_text())
        raise FileExistsError(f"selection already frozen at {out} ({existing['frozen_at']}); "
                              "delete it deliberately (and record why) to re-select")
    rec = {"selection": selection, "metrics_hash": config_hash(metrics.round(6).to_dict("list")),
           "prereg_hash": config_hash(prereg), "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "git_commit": _git_commit()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2, default=str))
    return rec


def assert_frozen(path: Path, prereg: dict) -> dict:
    path = Path(path)
    if not path.exists():
        raise SelectionNotFrozen(f"no frozen SAE selection at {path}; run `scfm sae select --freeze` first")
    rec = json.loads(path.read_text())
    if rec["prereg_hash"] != config_hash(prereg):
        raise SelectionNotFrozen(
            "pre-registration config changed after the SAE selection was frozen "
            f"(frozen {rec['prereg_hash']} != current {config_hash(prereg)})")
    return rec
