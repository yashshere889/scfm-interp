"""Sharded on-disk activation storage.

Activations are written as fixed-size ``.npy`` shards (float16 by default) plus
a JSON manifest and per-token metadata (cell id, gene id, position). Shards keep
the inode count low (Barkla quotas are per-file as well as per-byte) and let
readers stream in random order without loading everything.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

META_FIELDS = ("cell", "gene", "pos")


@dataclass
class ShardWriter:
    root: Path
    d_model: int
    shard_tokens: int = 1_000_000
    dtype: str = "float16"
    max_tokens: int | None = None
    _buf: list = field(default_factory=list)
    _meta: list = field(default_factory=list)
    _n_buf: int = 0
    _shards: list = field(default_factory=list)
    n_written: int = 0

    def __post_init__(self):
        self.root = Path(self.root)
        self.root.mkdir(parents=True, exist_ok=True)
        man = self.root / "manifest.json"
        if man.exists():  # resume
            m = json.loads(man.read_text())
            if m["d_model"] != self.d_model:
                raise ValueError("d_model mismatch with existing cache")
            self._shards = m["shards"]
            self.n_written = m["n_tokens"]

    @property
    def full(self) -> bool:
        return self.max_tokens is not None and self.n_written + self._n_buf >= self.max_tokens

    def add(self, acts: np.ndarray, meta: dict[str, np.ndarray]) -> None:
        if acts.ndim != 2 or acts.shape[1] != self.d_model:
            raise ValueError(f"expected (n, {self.d_model}), got {acts.shape}")
        if self.max_tokens is not None:
            room = self.max_tokens - self.n_written - self._n_buf
            if room <= 0:
                return
            acts = acts[:room]
            meta = {k: v[:room] for k, v in meta.items()}
        self._buf.append(acts.astype(self.dtype, copy=False))
        self._meta.append(np.stack([np.asarray(meta[k], dtype=np.int64) for k in META_FIELDS], 1))
        self._n_buf += len(acts)
        while self._n_buf >= self.shard_tokens:
            self._flush(self.shard_tokens)

    def _flush(self, n: int) -> None:
        acts = np.concatenate(self._buf)
        meta = np.concatenate(self._meta)
        out, rest = acts[:n], acts[n:]
        mout, mrest = meta[:n], meta[n:]
        idx = len(self._shards)
        np.save(self.root / f"shard_{idx:05d}.npy", out)
        np.save(self.root / f"meta_{idx:05d}.npy", mout)
        self._shards.append({"idx": idx, "n": int(len(out))})
        self.n_written += len(out)
        self._buf, self._meta = ([rest], [mrest]) if len(rest) else ([], [])
        self._n_buf = len(rest)
        self._write_manifest()

    def _write_manifest(self, final: bool = False) -> None:
        tmp = self.root / "manifest.json.tmp"
        tmp.write_text(json.dumps({
            "d_model": self.d_model, "dtype": self.dtype, "n_tokens": self.n_written,
            "shards": self._shards, "meta_fields": list(META_FIELDS), "complete": final,
        }, indent=1))
        tmp.replace(self.root / "manifest.json")

    def close(self) -> None:
        if self._n_buf:
            self._flush(self._n_buf)
        self._write_manifest(final=True)


class ShardReader:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.d_model = self.manifest["d_model"]
        self.n_tokens = self.manifest["n_tokens"]

    @property
    def complete(self) -> bool:
        return bool(self.manifest.get("complete"))

    def shard(self, i: int, mmap: bool = True) -> np.ndarray:
        return np.load(self.root / f"shard_{i:05d}.npy", mmap_mode="r" if mmap else None)

    def meta(self, i: int) -> np.ndarray:
        return np.load(self.root / f"meta_{i:05d}.npy")

    def iter_batches(self, batch_size: int, rng: np.random.Generator | None = None,
                     epochs: int = 1, with_meta: bool = False) -> Iterator:
        """Shuffled batches: shard order and within-shard order are permuted."""
        rng = rng or np.random.default_rng(0)
        ids = [s["idx"] for s in self.manifest["shards"]]
        for _ in range(epochs):
            for i in rng.permutation(ids):
                x = np.asarray(self.shard(i, mmap=False))
                m = self.meta(i) if with_meta else None
                order = rng.permutation(len(x))
                for s in range(0, len(x), batch_size):
                    sel = order[s:s + batch_size]
                    yield (x[sel], m[sel]) if with_meta else x[sel]

    def load_all(self, max_tokens: int | None = None, with_meta: bool = False):
        xs, ms, n = [], [], 0
        for s in self.manifest["shards"]:
            xs.append(np.asarray(self.shard(s["idx"])))
            if with_meta:
                ms.append(self.meta(s["idx"]))
            n += s["n"]
            if max_tokens and n >= max_tokens:
                break
        x = np.concatenate(xs)[:max_tokens] if xs else np.zeros((0, self.d_model), np.float16)
        if with_meta:
            return x, np.concatenate(ms)[:max_tokens]
        return x
