"""Experiment 2 baselines. A model claims regulatory knowledge only if it beats all three:

1. co-expression dictionary (ICA / NMF on the same cells' log-expression)
2. scVI latent (linearly decoded, so gene-level effects are read from the decoder)
3. random-initialisation twin (``ModelAdapter.random_twin``, same SAE pipeline)
"""
from .coexpr import CoexpressionDictionary
from .scvi_ldvae import LDVAEBaseline

__all__ = ["CoexpressionDictionary", "LDVAEBaseline"]
