"""Diagnostic metric tracking MiniMax-M1 CISPO loss, clipping, and exploration health."""

from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS

_CISPO_KEYS: tuple[tuple[str, str], ...] = (
    ("cispo_loss", "cispo/loss"),
    ("cispo_kl", "cispo/kl"),
    ("cispo_mean_reward", "cispo/mean_reward"),
    ("cispo_clipped_token_frac", "cispo/clipped_token_frac"),
    ("cispo_exploration_grad_alive_frac", "cispo/exploration_grad_alive_frac"),
    ("cispo_mean_ratio", "cispo/mean_ratio"),
)


def _as_float(value: Any) -> float:
    """Convert scalar float or detached Tensor to Python float."""
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("cispo_telemetry")
class CispoTelemetryMetric(Metric):
    """Accumulates ``cispo/*`` diagnostics from plain step-output dicts."""

    def __init__(self) -> None:
        """Initialize running sums and sample count."""
        self._sums: dict[str, float] = {out_key: 0.0 for _, out_key in _CISPO_KEYS}
        self._count = 0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``cispo_*`` keys when ``cispo_loss`` is present."""
        if batch_outputs.get("cispo_loss") is None:
            return
        for raw_key, out_key in _CISPO_KEYS:
            value = batch_outputs.get(raw_key)
            if value is not None:
                self._sums[out_key] += _as_float(value)
        self._count += 1

    def compute(self) -> dict[str, float]:
        """Return averaged ``cispo/*`` metrics, or ``{}`` when no samples were logged."""
        if self._count == 0:
            return {}
        n = float(self._count)
        return {out_key: total / n for out_key, total in self._sums.items()}

    def reset(self) -> None:
        """Clear all accumulated CISPO diagnostic statistics."""
        self._sums = {out_key: 0.0 for _, out_key in _CISPO_KEYS}
        self._count = 0
