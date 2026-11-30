"""Common adapter interface for every foundation model in the study.

One adapter per model keeps "differences between models" from being
"differences in method" (shared pipeline). The adapter owns everything model
specific: checkpoint loading, tokenisation, where residual streams live, and the
model's own readouts. Everything else (sampling, SAEs, statistics) is shared.

Canonical layout
----------------
Captured activations are always returned as ``(B, L, d)`` tensors whose
positions line up with ``Batch.gene_idx`` / ``Batch.valid``:

* gene-token models: B = cells, L = token positions;
* CellPLM (cells are tokens, tissues are sentences): B = cells, L = 1.

Hooks
-----
``hook_points()`` lists, per layer, the module and whether the residual stream
is its *output* (``"output"``) or its *input* (``"input"``, captured with a
forward pre-hook - used where the model adds residuals inline, e.g. scBERT's
Performer). ``layout`` says how the raw tensor is arranged:
``"bld"`` (batch first), ``"lbd"`` (sequence first, as in UCE's
``nn.TransformerEncoder`` with ``batch_first=False``) or ``"nd"`` (cells x d).

``forward(batch, layers, patch)`` captures the listed layers and optionally
replaces a layer's residual stream with ``patch[layer](h)`` (``h`` in canonical
layout). Patching is how SAE splicing (Embedding Recovery Score), feature
clamping (steering) and mean-ablation are implemented, once, for every model.
"""

from __future__ import annotations

import abc
import copy
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn

from ..data.genes import GeneIndex

PatchFn = Callable[[torch.Tensor], torch.Tensor]


@dataclass
class HookPoint:
    module: nn.Module
    kind: str = "output"   # "output" | "input"
    layout: str = "bld"    # "bld" | "lbd" | "nd"


@dataclass
class Batch:
    """Model inputs plus the alignment between positions and genes.

    gene_idx : (B, L) int64 index into the shared GeneIndex, -1 where the
               position is not a gene (CLS, chromosome, context, pad).
    valid    : (B, L) bool, real gene positions eligible for sampling.
    special  : (B, L) int8 token-type code: 0 gene, 1 cls, 2 pad, 3 context,
               4 other special (chromosome markers, start tokens).
    cell_ids : (B,) int64 row ids in the source AnnData / Census sample.
    """

    inputs: dict
    gene_idx: np.ndarray
    valid: np.ndarray
    special: np.ndarray
    cell_ids: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def n_cells(self) -> int:
        return len(self.cell_ids)


TOK_GENE, TOK_CLS, TOK_PAD, TOK_CONTEXT, TOK_OTHER = 0, 1, 2, 3, 4


def _to_canonical(h: torch.Tensor, layout: str) -> torch.Tensor:
    if layout == "bld":
        return h
    if layout == "lbd":
        return h.transpose(0, 1)
    if layout == "nd":
        return h.unsqueeze(1)
    raise ValueError(layout)


def _from_canonical(h: torch.Tensor, layout: str) -> torch.Tensor:
    if layout == "bld":
        return h
    if layout == "lbd":
        return h.transpose(0, 1)
    if layout == "nd":
        return h.squeeze(1)
    raise ValueError(layout)


class ModelAdapter(abc.ABC):
    name: str = "base"
    token_level: bool = True        # False for CellPLM (cell tokens only)
    has_context_tokens: bool = False

    def __init__(self, cfg: dict, genes: GeneIndex, device: str | None = None):
        self.cfg = cfg
        self.genes = genes
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model: nn.Module | None = None
        self.random_init = False

    # ------------------------------------------------------------ required
    @abc.abstractmethod
    def load(self) -> "ModelAdapter":
        """Load weights; must set ``self.model`` (in eval mode, on device)."""

    @abc.abstractmethod
    def hook_points(self) -> list[HookPoint]:
        """One HookPoint per layer, index = layer number (0-based)."""

    @abc.abstractmethod
    def tokenize(self, X, var_gene_idx: np.ndarray, cell_ids: np.ndarray,
                 rng: np.random.Generator, obs=None) -> Batch:
        """Build a Batch from a raw-count matrix (cells x genes).

        ``var_gene_idx`` maps the matrix columns to the shared GeneIndex.
        ``obs`` (optional DataFrame) carries per-cell metadata some models need
        (assay / modality / species tokens, spatial coordinates, batch)."""

    @abc.abstractmethod
    def _run(self, batch: Batch) -> dict:
        """Run the model forward on ``batch``; return a dict of raw outputs."""

    @abc.abstractmethod
    def cell_embedding(self, batch: Batch, patch: dict[int, PatchFn] | None = None) -> torch.Tensor:
        """The model's canonical cell embedding (as used in its paper)."""

    # ------------------------------------------------------------ optional
    def vocabulary(self) -> np.ndarray:
        """Shared-GeneIndex ids this model can tokenise."""
        raise NotImplementedError

    @property
    def d_model(self) -> int:
        return int(self.cfg["d_model"])

    @property
    def n_layers(self) -> int:
        return len(self.hook_points())

    def predict_expression(self, batch: Batch, patch: dict[int, PatchFn] | None = None) -> dict:
        """The model's own gene-level readout (masked-gene prediction, decoder
        output, generated counts, ...). Returns {"gene_idx": (G,), "values": (B, G)}."""
        raise NotImplementedError(f"{self.name} has no expression readout")

    def drop_genes(self, batch: Batch, gene_ids: Sequence[int]) -> Batch:
        """Remove the listed genes' tokens from every cell (TF-own-token control,
        in-silico deletion).

        Default: re-tokenise the cached raw counts with those genes' columns
        zeroed, using the same RNG seed so any stochastic sampling (UCE's
        expression-weighted gene sampling) is otherwise identical."""
        m = batch.meta
        if "X" not in m:
            raise RuntimeError("batch was built without cached inputs; tokenize(..., keep_inputs=True)")
        X = to_dense(m["X"]).copy()
        cols = np.isin(m["var_gene_idx"], np.asarray(gene_ids))
        X[:, cols] = 0
        return self.tokenize(X, m["var_gene_idx"], batch.cell_ids,
                             np.random.default_rng(m["rng_seed"]), obs=m.get("obs"))

    def scale_genes(self, batch: Batch, gene_ids: Sequence[int], factor: float) -> Batch:
        """Multiply the listed genes' counts by ``factor`` (in-silico knockdown)."""
        m = batch.meta
        X = to_dense(m["X"]).astype(np.float64).copy()
        cols = np.isin(m["var_gene_idx"], np.asarray(gene_ids))
        X[:, cols] = np.floor(X[:, cols] * factor)
        return self.tokenize(X, m["var_gene_idx"], batch.cell_ids,
                             np.random.default_rng(m["rng_seed"]), obs=m.get("obs"))

    @staticmethod
    def _cache_meta(X, var_gene_idx, rng: np.random.Generator, obs=None) -> dict:
        """Store raw inputs so a batch can be re-tokenised deterministically."""
        seed = int(rng.integers(0, 2**31 - 1))
        return {"X": X, "var_gene_idx": np.asarray(var_gene_idx), "rng_seed": seed, "obs": obs}

    # ------------------------------------------------------------ machinery
    def eval(self) -> "ModelAdapter":
        assert self.model is not None
        self.model.eval()
        return self

    @contextmanager
    def _hooks(self, layers: Sequence[int], patch: dict[int, PatchFn] | None,
               store: dict) -> Iterator[None]:
        hps = self.hook_points()
        handles = []
        patch = patch or {}
        wanted = set(layers) | set(patch)
        for li in sorted(wanted):
            hp = hps[li]
            if hp.kind == "output":
                def fwd_hook(mod, inp, out, li=li, hp=hp):
                    t = out[0] if isinstance(out, tuple) else out
                    canon = _to_canonical(t, hp.layout)
                    if li in patch:
                        canon = patch[li](canon)
                        new = _from_canonical(canon, hp.layout)
                        if li in layers:
                            store[li] = canon.detach()
                        return (new, *out[1:]) if isinstance(out, tuple) else new
                    if li in layers:
                        store[li] = canon.detach()
                    return None
                handles.append(hp.module.register_forward_hook(fwd_hook))
            elif hp.kind == "input":
                def pre_hook(mod, args, kwargs, li=li, hp=hp):
                    t = args[0] if args else kwargs.get("x", kwargs.get("src"))
                    canon = _to_canonical(t, hp.layout)
                    if li in patch:
                        canon = patch[li](canon)
                    if li in layers:
                        store[li] = canon.detach()
                    if li in patch:
                        new = _from_canonical(canon, hp.layout)
                        if args:
                            return (new, *args[1:]), kwargs
                        key = "x" if "x" in kwargs else "src"
                        kwargs = dict(kwargs)
                        kwargs[key] = new
                        return args, kwargs
                    return None
                handles.append(hp.module.register_forward_pre_hook(pre_hook, with_kwargs=True))
            else:
                raise ValueError(hp.kind)
        try:
            yield
        finally:
            for h in handles:
                h.remove()

    @torch.no_grad()
    def forward(self, batch: Batch, layers: Sequence[int] = (), patch: dict[int, PatchFn] | None = None,
                return_outputs: bool = False) -> dict:
        """Capture residual streams at ``layers`` (canonical (B, L, d))."""
        store: dict = {}
        with self._hooks(layers, patch, store):
            out = self._run(batch)
        res = {"acts": store}
        if return_outputs:
            res["outputs"] = out
        return res

    # ------------------------------------------------------------ twins
    def random_twin(self, seed: int = 0) -> "ModelAdapter":
        """Same architecture, freshly initialised weights (baseline 3).

        Frozen *input* features that are not learned by the model (ESM2 protein
        embeddings in UCE / TranscriptFormer, gene2vec in scBERT) are kept: they
        are inputs, not learning. Override ``frozen_input_params`` per adapter.
        """
        twin = copy.copy(self)
        twin.model = copy.deepcopy(self.model)
        torch.manual_seed(seed)
        keep = set(self.frozen_input_params())
        saved = {n: p.detach().clone() for n, p in twin.model.named_parameters() if n in keep}
        saved.update({n: b.detach().clone() for n, b in twin.model.named_buffers() if n in keep})
        for m in twin.model.modules():
            if hasattr(m, "reset_parameters") and callable(m.reset_parameters):
                try:
                    m.reset_parameters()
                except Exception:
                    pass
        # parameters of modules without reset_parameters: re-draw generically
        touched = {id(p) for m in twin.model.modules() if hasattr(m, "reset_parameters")
                   for p in m.parameters(recurse=False)}
        with torch.no_grad():
            for n, p in twin.model.named_parameters():
                if id(p) not in touched and n not in keep:
                    if p.dim() >= 2:
                        nn.init.xavier_uniform_(p)
                    else:
                        nn.init.zeros_(p)
            sd = twin.model.state_dict()
            for n, v in saved.items():
                sd[n].copy_(v)
        twin.random_init = True
        twin.model.eval()
        return twin

    def frozen_input_params(self) -> list[str]:
        return []

    # ------------------------------------------------------------ helpers
    def sample_positions(self, batch: Batch, n_per_cell: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Random valid positions, up to ``n_per_cell`` per cell (without replacement)."""
        rows, cols = [], []
        for b in range(batch.n_cells):
            v = np.flatnonzero(batch.valid[b])
            if len(v) == 0:
                continue
            take = v if len(v) <= n_per_cell else rng.choice(v, n_per_cell, replace=False)
            rows.append(np.full(len(take), b))
            cols.append(take)
        if not rows:
            return np.zeros(0, int), np.zeros(0, int)
        return np.concatenate(rows), np.concatenate(cols)

    def summary(self) -> dict:
        n_params = sum(p.numel() for p in self.model.parameters()) if self.model is not None else 0
        return {"name": self.name, "d_model": self.d_model, "n_layers": self.n_layers,
                "token_level": self.token_level, "n_params": n_params, "random_init": self.random_init}


def to_dense(X) -> np.ndarray:
    if hasattr(X, "toarray"):
        return X.toarray()
    return np.asarray(X)
