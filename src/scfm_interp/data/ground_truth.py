"""TF -> target ground truth: TRRUST v2, DoRothEA (A-B), ChIP-Atlas.

All loaders return ``{tf_symbol: {target_symbol: sign}}`` with sign in
{+1 activation, -1 repression, 0 unknown}. Files are downloaded on a viz node
by ``slurm/viz/download_data.sh`` (formats noted per loader).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pandas as pd

Network = dict[str, dict[str, int]]


def load_trrust(path: str | Path) -> Network:
    """TRRUST v2 human TSV: TF, target, mode (Activation/Repression/Unknown), PMIDs."""
    df = pd.read_csv(path, sep="\t", header=None, names=["tf", "target", "mode", "pmid"])
    sign = {"Activation": 1, "Repression": -1}
    net: Network = defaultdict(dict)
    for tf, tg, mode in df[["tf", "target", "mode"]].itertuples(index=False):
        s = sign.get(mode, 0)
        prev = net[tf].get(tg)
        net[tf][tg] = s if prev is None or prev == s else 0  # conflicting evidence -> unknown
    return dict(net)


def load_dorothea(path: str | Path, levels=("A", "B")) -> Network:
    """DoRothEA export (decoupler/OmniPath): source, target, confidence, mor."""
    df = pd.read_csv(path, sep=None, engine="python")
    df = df[df["confidence"].isin(levels)]
    net: Network = defaultdict(dict)
    for tf, tg, mor in df[["source", "target", "mor"]].itertuples(index=False):
        net[tf][tg] = int((mor > 0) - (mor < 0))
    return dict(net)


def load_chip_atlas(directory: str | Path, min_score: float = 500.0, window: str = "1k") -> Network:
    """ChIP-Atlas 'Target Genes' tables, one TSV per TF named ``<TF>.<window>.tsv``
    (columns: Target_genes, <TF>|Average, ...). Binding has no sign (0)."""
    net: Network = {}
    for f in sorted(Path(directory).glob(f"*.{window}.tsv")):
        tf = f.name.split(".")[0]
        df = pd.read_csv(f, sep="\t")
        avg = [c for c in df.columns if c.endswith("|Average")]
        if not avg:
            continue
        hits = df.loc[df[avg[0]] >= min_score, df.columns[0]].astype(str)
        net[tf] = {g: 0 for g in hits}
    return net


def union(*nets: Network) -> Network:
    out: Network = defaultdict(dict)
    for n in nets:
        for tf, tg in n.items():
            for g, s in tg.items():
                prev = out[tf].get(g)
                out[tf][g] = s if prev in (None, 0) else (prev if s in (0, prev) else 0)
    return dict(out)


def restrict(net: Network, genes: set[str]) -> Network:
    return {tf: {g: s for g, s in tg.items() if g in genes} for tf, tg in net.items() if tf in genes}
