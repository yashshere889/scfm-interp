import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def tmp_cfg(tmp_path, monkeypatch):
    """Project config with every storage tier redirected into tmp_path."""
    for tier in ("scratch", "fastscratch", "data", "localscratch"):
        monkeypatch.setenv(f"SCFM_PATHS_{tier.upper()}", str(tmp_path / tier))
    from scfm_interp.config import load_config

    return load_config()
