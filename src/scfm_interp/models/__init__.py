"""Model adapters. ``get_adapter(name, genes)`` builds one from configs/models/<name>.yaml."""

from __future__ import annotations

from importlib import import_module

from ..config import load_model_config
from .base import Batch, HookPoint, ModelAdapter

_REGISTRY = {
    "uce": "scfm_interp.models.uce:UCEAdapter",
    "cellplm": "scfm_interp.models.cellplm:CellPLMAdapter",
    "scbert": "scfm_interp.models.scbert:ScBERTAdapter",
    "nicheformer": "scfm_interp.models.nicheformer:NicheformerAdapter",
    "transcriptformer": "scfm_interp.models.transcriptformer:TranscriptFormerAdapter",
    "geneformer": "scfm_interp.models.geneformer:GeneformerAdapter",
    "scgpt": "scfm_interp.models.scgpt:ScGPTAdapter",
    "toy": "scfm_interp.models.toy:ToyAdapter",
}

# the seven models of the plan (config names); targets first, reference arms last
TARGET_MODELS = ["uce4", "uce33", "cellplm", "scbert", "nicheformer", "tf_sapiens"]
CROSS_SPECIES = ["tf_metazoa"]
REFERENCE_MODELS = ["geneformer", "scgpt"]
PROTEIN_TOKEN_MODELS = ["uce33", "tf_sapiens"]          # H3 group A
COUNT_RANK_MODELS = ["scbert", "cellplm", "nicheformer"]  # H3 group B


def adapter_class(kind: str):
    mod, cls = _REGISTRY[kind].split(":")
    return getattr(import_module(mod), cls)


def get_adapter(name: str, genes, device: str | None = None, load: bool = True) -> ModelAdapter:
    cfg = load_model_config(name)
    ad = adapter_class(cfg["adapter"])(cfg, genes, device)
    ad.config_name = name
    return ad.load() if load else ad


__all__ = ["Batch", "HookPoint", "ModelAdapter", "get_adapter", "adapter_class", "TARGET_MODELS",
           "REFERENCE_MODELS", "CROSS_SPECIES", "PROTEIN_TOKEN_MODELS", "COUNT_RANK_MODELS"]
