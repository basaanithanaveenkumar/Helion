"""Diagnostic metric tracking GSPO sequence/token ratio variance and clipping."""

from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS

_KEY_MAP: tuple[tuple[str, str], ...] = (
    ("gspo_loss", "gspo/loss"),
    ("gspo_seq_ratio_mean", "gspo/seq_ratio_mean"),
    ("gspo_seq_ratio_std", "gspo/seq_ratio_std"),
    ("gspo_token_ratio_std", "gspo/token_ratio_std"),
    ("gspo_clip_frac", "gspo/clip_frac"),
    ("gspo_mean_reward", "gspo/mean_reward"),
    ("gspo_kl", "gspo/kl"),
)


def _as_float(value: Any) -> float:
    """Convert scalar float, int, or detached Tensor to Python float."""
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("gspo_telemetry")
class GspoTelemetryMetric(Metric):
    """Accumulates GSPO loss, ratio mean/std, clip fraction, reward, and KL."""

    def __init__(self) -> None:
        """Initialize running sums and sample counts per GSPO key."""
        self._sums: dict[str, float] = {src: 0.0 for src, _ in _KEY_MAP}
        self._counts: dict[str, int] = {src: 0 for src, _ in _KEY_MAP}

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``gspo_*`` keys when present in ``batch_outputs``."""
        for src, _ in _KEY_MAP:
            raw = batch_outputs.get(src)
            if raw is not None:
                self._sums[src] += _as_float(raw)
                self._counts[src] += 1

    def compute(self) -> dict[str, float]:
        """Return averaged ``gspo/*`` diagnostic metrics, or ``{}`` when absent."""
        return {
            dst: self._sums[src] / float(self._counts[src])
            for src, dst in _KEY_MAP
            if self._counts[src] > 0
        }

    def reset(self) -> None:
        """Reset all accumulated GSPO diagnostic statistics."""
        self._sums = {src: 0.0 for src, _ in _KEY_MAP}
        self._counts = {src: 0 for src, _ in _KEY_MAP}
