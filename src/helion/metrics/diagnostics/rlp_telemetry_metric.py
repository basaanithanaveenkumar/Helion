"""Diagnostic metric tracking RLP information-gain pretraining telemetry."""

from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS

_KEY_MAP: tuple[tuple[str, str], ...] = (
    ("rlp_loss", "rlp/loss"),
    ("rlp_info_gain_mean", "rlp/info_gain_mean"),
    ("rlp_positive_gain_rate", "rlp/positive_gain_rate"),
    ("rlp_thought_len_mean", "rlp/thought_len_mean"),
    ("rlp_truncation_rate", "rlp/truncation_rate"),
    ("rlp_thought_entropy", "rlp/thought_entropy"),
    ("rlp_kl", "rlp/kl"),
    ("rlp_ntp_loss", "rlp/ntp_loss"),
)


def _as_float(value: Any) -> float:
    """Convert scalar float or detached Tensor to Python float."""
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("rlp_telemetry")
class RlpTelemetryMetric(Metric):
    """Accumulates ``rlp/*`` diagnostics when RLP keys are present in ``batch_outputs``."""

    def __init__(self) -> None:
        """Initialize running sums and step counter."""
        self._sums: dict[str, float] = {src: 0.0 for src, _ in _KEY_MAP}
        self._counts: dict[str, int] = {src: 0 for src, _ in _KEY_MAP}

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest RLP telemetry scalars from ``batch_outputs`` when ``rlp_loss`` is present."""
        if batch_outputs.get("rlp_loss") is None:
            return
        for src, _ in _KEY_MAP:
            raw = batch_outputs.get(src)
            if raw is not None:
                self._sums[src] += _as_float(raw)
                self._counts[src] += 1

    def compute(self) -> dict[str, float]:
        """Return averaged ``rlp/*`` metrics, or ``{}`` when no RLP steps were observed."""
        if self._counts["rlp_loss"] == 0:
            return {}
        return {
            dst: self._sums[src] / float(self._counts[src])
            for src, dst in _KEY_MAP
            if self._counts[src] > 0
        }

    def reset(self) -> None:
        """Reset all accumulated RLP telemetry state."""
        self._sums = {src: 0.0 for src, _ in _KEY_MAP}
        self._counts = {src: 0 for src, _ in _KEY_MAP}
