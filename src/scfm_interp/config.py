"""YAML configuration loading with environment expansion and overrides.

Rules
-----
* ``${VAR}`` inside any string is expanded from ``os.environ`` (missing vars are
  left untouched so they are easy to spot in errors).
* ``SCFM_<SECTION>_<KEY>`` environment variables override top-level
  ``section.key`` values (one level deep, which covers paths/compute/budgets).
* Configs can ``include:`` other YAML files (relative to the including file);
  later keys win, dicts are merged recursively.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_RE.sub(lambda m: os.environ.get(m.group(1), m.group(0)), value)
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    return value


def deep_merge(base: dict, override: Mapping) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _coerce(raw: str) -> Any:
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def _apply_env_overrides(cfg: dict, prefix: str = "SCFM_") -> dict:
    for key, raw in os.environ.items():
        if not key.startswith(prefix):
            continue
        parts = key[len(prefix):].lower().split("_", 1)
        if len(parts) != 2:
            continue
        section, sub = parts
        if section in cfg and isinstance(cfg[section], dict):
            # match keys case-insensitively, keeping the original spelling
            match = next((k for k in cfg[section] if k.lower() == sub), sub)
            cfg[section][match] = _coerce(raw)
    return cfg


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    with open(path) as fh:
        data = yaml.safe_load(fh) or {}
    includes = data.pop("include", []) or []
    if isinstance(includes, str):
        includes = [includes]
    merged: dict = {}
    for inc in includes:
        merged = deep_merge(merged, load_yaml((path.parent / inc).resolve()))
    return deep_merge(merged, data)


def load_config(path: str | Path | None = None, *, overrides: Mapping | None = None) -> dict:
    """Load ``configs/project.yaml`` merged with an optional experiment config."""
    cfg = load_yaml(CONFIG_DIR / "project.yaml")
    if path is not None:
        p = Path(path)
        if not p.is_absolute() and not p.exists():
            p = CONFIG_DIR / p
        cfg = deep_merge(cfg, load_yaml(p))
    if overrides:
        cfg = deep_merge(cfg, overrides)
    cfg = _expand(cfg)
    return _apply_env_overrides(cfg)


def load_model_config(name: str) -> dict:
    """Load ``configs/models/<name>.yaml`` (with env expansion)."""
    path = CONFIG_DIR / "models" / f"{name}.yaml"
    extra = os.environ.get("SCFM_EXTRA_MODEL_CONFIGS")  # e.g. test fixtures, private overrides
    if extra and (Path(extra) / f"{name}.yaml").exists():
        path = Path(extra) / f"{name}.yaml"
    if not path.exists():
        known = sorted(p.stem for p in (CONFIG_DIR / "models").glob("*.yaml"))
        raise KeyError(f"unknown model config {name!r}; known: {known}")
    return _expand(load_yaml(path))


def config_hash(cfg: Mapping) -> str:
    """Stable short hash of a config (used to freeze pre-registered choices)."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]
