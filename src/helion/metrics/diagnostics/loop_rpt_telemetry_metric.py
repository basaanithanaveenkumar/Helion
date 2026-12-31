"""Diagnostic metric tracking LoopRPT latent RL telemetry."""

from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS

_TELEMETRY_KEYS: tuple[tuple[str, str], ...] = (
    ("loop_rpt_loss", "loop_rpt/loss"),
    ("loop_rpt_info_gain_mean", "loop_rpt/info_gain_mean"),
    ("loop_rpt_exit_entropy", "loop_rpt/exit_entropy"),
    ("loop_rpt_exit_kl", "loop_rpt/exit_kl"),
    ("loop_rpt_expected_loops", "loop_rpt/expected_loops"),
    ("loop_rpt_positive_gain_rate", "loop_rpt/positive_gain_rate"),
)


def _as_float(value: Any) -> float:
    """Convert scalar float or detached Tensor to Python float."""
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("loop_rpt_telemetry")
class LoopRptTelemetryMetric(Metric):
    """Accumulates ``loop_rpt/*`` telemetry scalars when present in ``batch_outputs``."""

    def __init__(self) -> None:
        """Initialize running sums and sample count."""
        self._sums: dict[str, float] = {src: 0.0 for src, _ in _TELEMETRY_KEYS}
        self._count = 0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest LoopRPT telemetry keys if ``loop_rpt_loss`` is present."""
        if batch_outputs.get("loop_rpt_loss") is None:
            return
        for src, _ in _TELEMETRY_KEYS:
            raw = batch_outputs.get(src)
            if raw is not None:
                self._sums[src] += _as_float(raw)
        self._count += 1

    def compute(self) -> dict[str, float]:
        """Return averaged ``loop_rpt/*`` dictionary, or ``{}`` when no samples were logged."""
        if self._count == 0:
            return {}
        n = float(self._count)
        return {dst: self._sums[src] / n for src, dst in _TELEMETRY_KEYS}

    def reset(self) -> None:
        """Reset all accumulated LoopRPT telemetry statistics."""
        self._sums = {src: 0.0 for src, _ in _TELEMETRY_KEYS}
        self._count = 0
