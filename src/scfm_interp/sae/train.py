"""Streaming, multi-configuration SAE training.

Barkla allows at most 1000 queued jobs per user (Job limits §11) and the SAE
sweep is 18 configurations x 3 seeds per layer. Rather than one job per SAE,
``MultiSAETrainer`` trains a *group* of SAEs on the same activation stream: each
batch is read (or extracted from the model) once and fed to every SAE. Groups
are sized to fit GPU memory; a job array runs one group per task.

Sources
-------
Any iterator yielding float tensors/arrays of shape (batch, d_model):
* a cached shard directory (``ShardReader.iter_batches``), or
* a live extraction stream from a model adapter (``activations.extract.stream``),
  which is what the plan asks for ("stream these straight into SAE training").
Live streams go through :class:`ShuffleBuffer` so consecutive tokens from the
same cell do not land in the same batch.

Resumption: the full state (all SAEs, optimisers, step, tokens, buffer RNG) is
checkpointed atomically on a timer and on SIGTERM/SIGUSR1, so pre-empted jobs on
gpu-a100-lowbig / gpu-a-lowsmall resume where they left off after requeue.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
import torch

from ..utils.checkpoint import Checkpointer, atomic_write_json
from ..utils.log import get_logger
from .model import SAEConfig, SparseAutoencoder

log = get_logger("scfm.sae.train")


class ShuffleBuffer:
    """Token shuffle buffer: fill to capacity, emit random batches, refill."""

    def __init__(self, source: Iterable, capacity: int, batch_size: int, d_model: int,
                 seed: int = 0, refill_fraction: float = 0.5):
        self.source = iter(source)
        self.cap = capacity
        self.bs = batch_size
        self.buf = torch.empty((capacity, d_model), dtype=torch.float16)
        self.n = 0
        self.g = torch.Generator().manual_seed(seed)
        self.refill_at = int(capacity * refill_fraction)
        self.exhausted = False
        self._carry = None  # remainder of a source chunk that did not fit

    def _fill(self):
        while self.n < self.cap:
            if self._carry is None:
                if self.exhausted:
                    break
                try:
                    x = next(self.source)
                except StopIteration:
                    self.exhausted = True
                    break
                self._carry = torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x).to(torch.float16).cpu()
            x = self._carry
            take = min(len(x), self.cap - self.n)
            self.buf[self.n:self.n + take] = x[:take]
            self.n += take
            self._carry = x[take:] if take < len(x) else None

    def __iter__(self) -> Iterator[torch.Tensor]:
        self._fill()
        while self.n >= self.bs or (self.exhausted and self.n > 0) or self._carry is not None:
            perm = torch.randperm(self.n, generator=self.g)
            self.buf[: self.n] = self.buf[perm]
            while self.n > self.refill_at or (self.exhausted and self._carry is None and self.n > 0):
                take = min(self.bs, self.n)
                out = self.buf[self.n - take:self.n].clone()
                self.n -= take
                yield out
            self._fill()


def lr_at(step: int, total: int, base: float, warmup: int = 1000, decay_frac: float = 0.2) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    decay_start = int(total * (1 - decay_frac))
    if step < decay_start:
        return base
    return base * max(0.0, (total - step) / max(1, total - decay_start))


class MultiSAETrainer:
    def __init__(self, configs: Sequence[SAEConfig], out_dir: Path, total_tokens: int,
                 batch_size: int = 4096, device: str | None = None,
                 checkpoint_minutes: float = 20.0, log_every: int = 500, grad_clip: float = 1.0):
        self.configs = list(configs)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.total_tokens = int(total_tokens)
        self.bs = batch_size
        self.total_steps = math.ceil(self.total_tokens / batch_size)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.log_every = log_every
        self.grad_clip = grad_clip
        self.saes = {c.name: SparseAutoencoder(c).to(self.device) for c in self.configs}
        self.opts = {n: torch.optim.Adam(s.parameters(), lr=s.cfg.lr, betas=(0.9, 0.999))
                     for n, s in self.saes.items()}
        self.step = 0
        self.tokens = 0
        self.history: list[dict] = []
        self.ck = Checkpointer(self.out_dir / "trainer_state.pt", every_minutes=checkpoint_minutes)
        self._normalised = False

    # ------------------------------------------------------------- state
    def _state(self) -> dict:
        return {"step": self.step, "tokens": self.tokens, "history": self.history,
                "normalised": self._normalised,
                "saes": {n: s.state() for n, s in self.saes.items()},
                "opts": {n: o.state_dict() for n, o in self.opts.items()},
                "torch_rng": torch.get_rng_state()}

    def resume(self) -> bool:
        st = self.ck.load()
        if not st:
            return False
        for n, s in self.saes.items():
            s.load_state_dict(st["saes"][n]["state_dict"])
            self.opts[n].load_state_dict(st["opts"][n])
        self.step, self.tokens = st["step"], st["tokens"]
        self.history = st["history"]
        self._normalised = st["normalised"]
        torch.set_rng_state(st["torch_rng"])
        log.info("resumed at step %d (%d tokens)%s", self.step, self.tokens,
                 " [final]" if st.get("_final") else "")
        return True

    def done(self) -> bool:
        return self.tokens >= self.total_tokens

    # ----------------------------------------------------------- training
    @torch.no_grad()
    def fit_normalisation(self, sample: torch.Tensor) -> None:
        sample = torch.as_tensor(sample).float().to(self.device)
        for s in self.saes.values():
            s.fit_normalisation(sample)
            # geometric-median-ish init of b_dec at 0 in normalised space is fine
        self._normalised = True

    def train(self, batches: Iterable, normalisation_sample: torch.Tensor | None = None,
              skip_batches: int = 0) -> dict:
        """Consume ``batches`` until ``total_tokens``.

        ``skip_batches`` lets a resumed run fast-forward a deterministic cached
        stream; live streams are simply continued (the data is i.i.d.).
        """
        it = iter(batches)
        if not self._normalised:
            if normalisation_sample is None:
                first = [torch.as_tensor(np.asarray(next(it))) for _ in range(8)]
                normalisation_sample = torch.cat(first)
                pending = first
            else:
                pending = []
            self.fit_normalisation(normalisation_sample)
        else:
            pending = []
        for _ in range(skip_batches):
            next(it, None)
        t0 = time.time()

        def gen():
            yield from pending
            yield from it

        for xb in gen():
            if self.done():
                break
            x = torch.as_tensor(np.asarray(xb) if not torch.is_tensor(xb) else xb).to(self.device).float()
            rec = {"step": self.step}
            for n, sae in self.saes.items():
                sae.train()
                for g in self.opts[n].param_groups:
                    g["lr"] = lr_at(self.step, self.total_steps, sae.cfg.lr)
                out = sae.loss(x)
                self.opts[n].zero_grad(set_to_none=True)
                out["loss"].backward()
                sae.remove_parallel_grad()
                torch.nn.utils.clip_grad_norm_(sae.parameters(), self.grad_clip)
                self.opts[n].step()
                sae.renorm_decoder()
                sae.update_firing(out["h"].detach())
                if self.step % self.log_every == 0:
                    with torch.no_grad():
                        xn = sae.normalise(x)
                        fvu = out["mse"].item() / xn.sub(xn.mean(0)).pow(2).sum(-1).mean().clamp_min(1e-8).item()
                        rec[n] = {"mse": out["mse"].item(), "fvu": fvu, "aux": float(out["aux"]),
                                  "dead_frac": out["n_dead"] / sae.cfg.n_features,
                                  "l0": float((out["h"] > 0).sum(-1).float().mean())}
            self.step += 1
            self.tokens += len(x)
            if self.step % self.log_every == 0 or self.step == 1:
                self.history.append(rec)
                rate = self.tokens / max(1e-6, time.time() - t0)
                summ = {n: round(v["fvu"], 4) for n, v in rec.items() if isinstance(v, dict)}
                log.info("step %d tokens %.2fM (%.0f tok/s) fvu=%s", self.step, self.tokens / 1e6, rate, summ)
            if self.ck.due():
                self.ck.save(self._state())
                if self.ck.stop_requested:
                    log.warning("stop requested (pre-emption / wall clock); checkpointed at step %d", self.step)
                    return {"status": "interrupted", "step": self.step}
        self.finalise()
        return {"status": "complete", "step": self.step, "tokens": self.tokens}

    def finalise(self) -> None:
        for n, sae in self.saes.items():
            d = self.out_dir / n
            d.mkdir(parents=True, exist_ok=True)
            sae.eval()
            sae.save(d / "sae.pt")
            atomic_write_json({"config": asdict(sae.cfg), "tokens": self.tokens, "steps": self.step}, d / "config.json")
        atomic_write_json(self.history, self.out_dir / "history.json")
        self.ck.save(self._state(), final=True)


def sweep_configs(d_model: int, expansions=(4, 8, 16), ks=(16, 32, 64),
                  kinds=("topk", "batchtopk"), seeds=(0, 1, 2), lr: float = 2e-4,
                  dead_tokens: int = 10_000_000) -> list[SAEConfig]:
    """The plan's sweep: {TopK, BatchTopK} x {4,8,16}x x k in {16,32,64} x 3 seeds = 54."""
    return [SAEConfig(d_model=d_model, expansion=e, k=k, kind=kind, seed=s, lr=lr, dead_tokens=dead_tokens)
            for kind in kinds for e in expansions for k in ks for s in seeds]


def group_configs(configs: Sequence[SAEConfig], max_params: float) -> list[list[SAEConfig]]:
    """Greedy bin-packing of SAEs into groups whose total parameter count fits."""
    groups, cur, cur_p = [], [], 0.0
    for c in sorted(configs, key=lambda c: -c.n_features):
        p = 2 * c.n_features * c.d_model * 3  # weights + 2 Adam moments
        if cur and cur_p + p > max_params:
            groups.append(cur)
            cur, cur_p = [], 0.0
        cur.append(c)
        cur_p += p
    if cur:
        groups.append(cur)
    return groups
