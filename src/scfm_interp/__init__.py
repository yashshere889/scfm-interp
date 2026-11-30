"""Interpretability of unstudied single-cell foundation models.

Package layout
--------------
config / paths      configuration loading and Barkla storage tiers
stats               intervals, multiple testing, permutation tests, matched nulls, enrichment
sae                 TopK / BatchTopK sparse autoencoders, training, quality metrics, selection
models              one adapter per foundation model behind a common interface
activations         activation extraction, token sampling, sharded float16 caches
data                Census sampling, Perturb-seq, ground-truth networks, annotations, orthologs
baselines           co-expression dictionaries, scVI, random-initialisation twins
experiments         Experiments 1-4 of the plan
"""

__version__ = "0.1.0"
