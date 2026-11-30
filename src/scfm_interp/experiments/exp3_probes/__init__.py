"""Experiment 3: model-specific mechanistic probes (H4, H5).

Every probe reports one row in a shared table: probe, model, effect size,
95% interval, null value, passed (``ProbeResult``)."""
from dataclasses import asdict, dataclass


@dataclass
class ProbeResult:
    probe: str
    model: str
    effect: float
    lower: float
    upper: float
    null: float
    passed: bool
    note: str = ""

    def row(self) -> dict:
        return asdict(self)
