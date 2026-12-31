"""Diagnostic metric tracking ScaleRL scaling-law fit parameters and stage KL telemetry."""

from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS

_TELEMETRY_KEYS: dict[str, str] = {
    "scale_rl_r0": "scale_rl/r0",
    "scale_rl_asymptote_a": "scale_rl/asymptote_a",
    "scale_rl_c_mid": "scale_rl/c_mid",
    "scale_rl_slope_b": "scale_rl/slope_b",
    "scale_rl_r_squared": "scale_rl/r_squared",
    "scale_rl_kl_coeff": "scale_rl/kl_coeff",
    "scale_rl_stage_index": "scale_rl/stage_index",
}


def _as_float(value: Any) -> float:
    """Convert scalar float or detached Tensor to Python float."""
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("scale_rl_telemetry")
class ScaleRlTelemetryMetric(Metric):
    """Accumulates ScaleRL fit and frontier-stage telemetry; returns ``{}`` when absent."""

    def __init__(self) -> None:
        """Initialize per-key running sums and observation counts."""
        self._sums: dict[str, float] = {}
        self._counts: dict[str, int] = {}

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest any recognized ``scale_rl_*`` scalar entries from ``batch_outputs``."""
        for raw_key, metric_key in _TELEMETRY_KEYS.items():
            raw_val = batch_outputs.get(raw_key)
            if raw_val is None or isinstance(raw_val, bool):
                continue
            self._sums[metric_key] = self._sums.get(metric_key, 0.0) + _as_float(raw_val)
            self._counts[metric_key] = self._counts.get(metric_key, 0) + 1

    def compute(self) -> dict[str, float]:
        """Return mean values for observed ``scale_rl/*`` metrics, or ``{}`` if none seen."""
        if not self._counts:
            return {}
        return {key: self._sums[key] / float(count) for key, count in self._counts.items()}

    def reset(self) -> None:
        """Clear all accumulated ScaleRL telemetry counters."""
        self._sums.clear()
        self._counts.clear()
