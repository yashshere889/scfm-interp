"""Deterministic seeding. ``rng_for`` derives independent streams per purpose."""

from __future__ import annotations

import hashlib
import os
import random

import numpy as np


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


def rng_for(base_seed: int, *keys: object) -> np.random.Generator:
    """Independent, reproducible generator for (base_seed, *keys)."""
    h = hashlib.sha256(("|".join(map(str, (base_seed, *keys)))).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))
