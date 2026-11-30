"""TopK and BatchTopK sparse autoencoders.

Architecture (Gao et al. 2024; Bussmann et al. 2024 for BatchTopK):

    x_n  = (x - mu) / s                       input normalisation (stored)
    z    = (x_n - b_dec) @ W_enc + b_enc      pre-activations
    h    = TopK_k(ReLU(z))                    per-token top-k        (kind="topk")
         = BatchTopK_{k*B}(ReLU(z))           top k*B over the batch (kind="batchtopk", training)
         = ReLU(z) * (z > theta)              learned threshold      (kind="batchtopk", inference)
    x_n^ = h @ W_dec + b_dec                  W_dec rows have unit norm (one row per feature)
    x^   = x_n^ * s + mu

Normalisation: mu is the activation mean and s = sqrt(E||x - mu||^2 / d), so
normalised inputs have mean squared norm d. Both are estimated from a sample
before training and saved with the SAE, so reconstructions can be spliced back
into the model.

Note on the decoder norm: the reference bio-sae implementation stores the
decoder as ``nn.Linear(n_features, d_model)`` and normalises ``weight`` along
dim=1, which normalises rows of the (d_model, n_features) matrix, i.e. across
features, not each feature's decoder vector. Here W_dec is (n_features, d_model)
and every feature direction is unit-norm, which is what the interpretability
analyses (decoder cosine matching, steering) assume.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SAEConfig:
    d_model: int
    expansion: int = 8
    k: int = 32
    kind: str = "topk"            # "topk" | "batchtopk"
    seed: int = 0
    lr: float = 2e-4
    aux_k: int | None = None      # default: 2*k (capped at n_features // 2)
    aux_coef: float = 1.0 / 32
    dead_tokens: int = 10_000_000  # a feature is dead if it hasn't fired in this many tokens
    threshold_momentum: float = 0.99

    @property
    def n_features(self) -> int:
        return self.d_model * self.expansion

    @property
    def name(self) -> str:
        return f"{self.kind}_x{self.expansion}_k{self.k}_s{self.seed}"


class SparseAutoencoder(nn.Module):
    def __init__(self, cfg: SAEConfig):
        super().__init__()
        self.cfg = cfg
        d, f = cfg.d_model, cfg.n_features
        g = torch.Generator().manual_seed(cfg.seed)
        W_dec = torch.randn(f, d, generator=g)
        W_dec = F.normalize(W_dec, dim=1)
        self.W_dec = nn.Parameter(W_dec)
        self.W_enc = nn.Parameter(W_dec.t().clone())  # tied init (Gao et al.)
        self.b_enc = nn.Parameter(torch.zeros(f))
        self.b_dec = nn.Parameter(torch.zeros(d))
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("scale", torch.ones(()))
        self.register_buffer("threshold", torch.zeros(()))  # BatchTopK inference threshold
        self.register_buffer("last_fired", torch.zeros(f, dtype=torch.long))  # tokens since fired
        self.register_buffer("tokens_seen", torch.zeros((), dtype=torch.long))

    # ------------------------------------------------------------------ norm
    @torch.no_grad()
    def fit_normalisation(self, x: torch.Tensor) -> None:
        x = x.float()
        mu = x.mean(0)
        s = ((x - mu).pow(2).sum(1).mean() / x.shape[1]).sqrt().clamp_min(1e-8)
        self.mu.copy_(mu)
        self.scale.copy_(s)
        # initialise the decoder bias at the (normalised) geometric centre: zero
        self.b_dec.zero_()

    def normalise(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() - self.mu) / self.scale

    def denormalise(self, xn: torch.Tensor) -> torch.Tensor:
        return xn * self.scale + self.mu

    # ---------------------------------------------------------------- coding
    def pre_acts(self, xn: torch.Tensor) -> torch.Tensor:
        return (xn - self.b_dec) @ self.W_enc + self.b_enc

    def _topk(self, z: torch.Tensor, k: int) -> torch.Tensor:
        vals, idx = torch.topk(z, k, dim=-1)
        h = torch.zeros_like(z)
        h.scatter_(-1, idx, F.relu(vals))
        return h

    def _batch_topk(self, z: torch.Tensor, k: int) -> torch.Tensor:
        zr = F.relu(z)
        n_keep = min(k * z.shape[0], zr.numel())
        flat = zr.flatten()
        vals, idx = torch.topk(flat, n_keep)
        h = torch.zeros_like(flat)
        h[idx] = vals
        return h.view_as(z)

    def encode(self, x: torch.Tensor, normalised: bool = False) -> torch.Tensor:
        xn = x if normalised else self.normalise(x)
        z = self.pre_acts(xn)
        if self.cfg.kind == "topk":
            return self._topk(z, self.cfg.k)
        if self.cfg.kind == "batchtopk":
            if self.training:
                return self._batch_topk(z, self.cfg.k)
            return F.relu(z) * (z > self.threshold)
        raise ValueError(f"unknown SAE kind {self.cfg.kind}")

    def decode(self, h: torch.Tensor, denormalise: bool = True) -> torch.Tensor:
        xn = h @ self.W_dec + self.b_dec
        return self.denormalise(xn) if denormalise else xn

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(x)
        return self.decode(h), h

    # -------------------------------------------------------------- training
    def loss(self, x: torch.Tensor) -> dict:
        xn = self.normalise(x)
        z = self.pre_acts(xn)
        if self.cfg.kind == "topk":
            h = self._topk(z, self.cfg.k)
        else:
            h = self._batch_topk(z, self.cfg.k)
            with torch.no_grad():  # running estimate of the min active value
                active = h[h > 0]
                if active.numel():
                    m = self.cfg.threshold_momentum
                    self.threshold.mul_(m).add_((1 - m) * active.min())
        xn_hat = h @ self.W_dec + self.b_dec
        err = xn - xn_hat
        mse = err.pow(2).sum(-1).mean()
        out = {"mse": mse, "h": h}
        # AuxK: let dead latents reconstruct the residual error (Gao et al. §A.2)
        dead = self.last_fired >= self.cfg.dead_tokens
        n_dead = int(dead.sum())
        aux = torch.zeros((), device=x.device)
        if n_dead > 0 and self.cfg.aux_coef > 0:
            aux_k = min(self.cfg.aux_k or 2 * self.cfg.k, n_dead, self.cfg.n_features // 2)
            z_dead = z.masked_fill(~dead, float("-inf"))
            vals, idx = torch.topk(z_dead, aux_k, dim=-1)
            h_aux = torch.zeros_like(z).scatter_(-1, idx, F.relu(vals))
            err_hat = h_aux @ self.W_dec
            aux = (err.detach() - err_hat).pow(2).sum(-1).mean() / err.detach().pow(2).sum(-1).mean().clamp_min(1e-8)
        out["aux"] = aux
        out["loss"] = mse + self.cfg.aux_coef * aux
        out["n_dead"] = n_dead
        return out

    @torch.no_grad()
    def update_firing(self, h: torch.Tensor) -> None:
        fired = (h > 0).any(0)
        n = h.shape[0]
        self.last_fired.add_(n)
        self.last_fired[fired] = 0
        self.tokens_seen.add_(n)

    @torch.no_grad()
    def renorm_decoder(self) -> None:
        self.W_dec.data = F.normalize(self.W_dec.data, dim=1)

    @torch.no_grad()
    def remove_parallel_grad(self) -> None:
        """Project out the gradient component parallel to each decoder row."""
        if self.W_dec.grad is None:
            return
        W = self.W_dec.data
        g = self.W_dec.grad
        self.W_dec.grad = g - (g * W).sum(1, keepdim=True) * W

    # ----------------------------------------------------------------- io
    def state(self) -> dict:
        return {"config": asdict(self.cfg), "state_dict": self.state_dict()}

    def save(self, path: str | Path) -> None:
        from ..utils.checkpoint import atomic_torch_save

        atomic_torch_save(self.state(), Path(path))

    @classmethod
    def from_state(cls, st: dict) -> "SparseAutoencoder":
        sae = cls(SAEConfig(**st["config"]))
        sae.load_state_dict(st["state_dict"])
        # inference mode by default: BatchTopK must use its learned threshold,
        # not batch-level selection, once training is over
        return sae.eval()

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "SparseAutoencoder":
        st = torch.load(path, map_location=device, weights_only=False)
        return cls.from_state(st).to(device)

    def export_bio_sae(self, path: str | Path) -> None:
        """Write weights in the bio-sae TopKSAE checkpoint layout (for atlas tooling).

        bio-sae subtracts a stored activation mean and has no scale, so the
        scale is folded into the encoder/decoder weights.
        """
        s = float(self.scale)
        enc_w = (self.W_enc / s).t().contiguous()                  # (F, d)
        enc_b = self.b_enc - (self.b_dec @ self.W_enc)             # fold pre-bias
        dec_w = (self.W_dec * s).t().contiguous()                  # (d, F)
        dec_b = self.b_dec * s
        torch.save({
            "model_state_dict": {"W_enc.weight": enc_w, "W_enc.bias": enc_b,
                                 "W_dec.weight": dec_w, "W_dec.bias": dec_b},
            "d_model": self.cfg.d_model, "n_features": self.cfg.n_features, "k": self.cfg.k,
            "activation_mean": self.mu.cpu().numpy(),
        }, path)
