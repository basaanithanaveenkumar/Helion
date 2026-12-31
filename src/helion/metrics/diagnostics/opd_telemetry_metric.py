"""Diagnostic metric tracking OPD/MOPD distillation loss, advantage, and divergence."""

from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS

_SCALAR_KEY_MAP: tuple[tuple[str, str], ...] = (
    ("opd_loss", "opd/loss"),
    ("opd_mean_advantage", "opd/mean_advantage"),
    ("opd_reverse_kl", "opd/reverse_kl"),
    ("opd_jsd", "opd/jsd"),
    ("opd_forward_kl", "opd/forward_kl"),
)
_DOMAIN_PREFIX = "opd_domain_loss_"


def _as_float(value: Any) -> float:
    """Convert scalar float or detached Tensor to Python float."""
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("opd_telemetry")
class OpdTelemetryMetric(Metric):
    """Accumulates ``opd/*`` telemetry keys when present in ``batch_outputs``."""

    def __init__(self) -> None:
        """Initialize running sums and per-key observation counts."""
        self._sums: dict[str, float] = {}
        self._counts: dict[str, int] = {}

    def _record(self, metric_name: str, raw_value: Any) -> None:
        """Add one scalar observation to ``metric_name``."""
        self._sums[metric_name] = self._sums.get(metric_name, 0.0) + _as_float(raw_value)
        self._counts[metric_name] = self._counts.get(metric_name, 0) + 1

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``opd_*`` scalar and per-domain loss keys if present."""
        for raw_key, metric_name in _SCALAR_KEY_MAP:
            raw_val = batch_outputs.get(raw_key)
            if raw_val is not None:
                self._record(metric_name, raw_val)
        for key, raw_val in batch_outputs.items():
            if key.startswith(_DOMAIN_PREFIX) and raw_val is not None:
                domain = key.removeprefix(_DOMAIN_PREFIX)
                self._record(f"opd/domain_loss_{domain}", raw_val)

    def compute(self) -> dict[str, float]:
        """Return averaged ``opd/*`` telemetry dict, or ``{}`` when inactive."""
        if not self._counts:
            return {}
        return {name: self._sums[name] / float(count) for name, count in self._counts.items()}

    def reset(self) -> None:
        """Reset all accumulated OPD telemetry statistics."""
        self._sums.clear()
        self._counts.clear()
