"""Diagnostic metric tracking DAPO post-training telemetry."""

from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS

_TELEMETRY_KEYS: tuple[tuple[str, str], ...] = (
    ("dapo_loss", "dapo/loss"),
    ("dapo_mean_reward", "dapo/mean_reward"),
    ("dapo_kl", "dapo/kl"),
    ("dapo_clip_low_frac", "dapo/clip_low_frac"),
    ("dapo_clip_high_frac", "dapo/clip_high_frac"),
    ("dapo_zero_var_frac", "dapo/zero_var_frac"),
    ("dapo_overlong_penalty_mean", "dapo/overlong_penalty_mean"),
    ("dapo_kept_groups", "dapo/kept_groups"),
    ("dapo_skipped_step", "dapo/skipped_step"),
)


def _as_float(value: Any) -> float:
    """Convert scalar float or detached Tensor to Python float."""
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("dapo_telemetry")
class DapoTelemetryMetric(Metric):
    """Accumulates DAPO loss, clipping, sampling, and overlong shaping diagnostics."""

    def __init__(self) -> None:
        """Initialize running sums and sample count."""
        self._sums: dict[str, float] = {out_key: 0.0 for _, out_key in _TELEMETRY_KEYS}
        self._counts: dict[str, int] = {out_key: 0 for _, out_key in _TELEMETRY_KEYS}

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``dapo_*`` diagnostic keys when present."""
        for src_key, out_key in _TELEMETRY_KEYS:
            raw_val = batch_outputs.get(src_key)
            if raw_val is None:
                continue
            self._sums[out_key] += _as_float(raw_val)
            self._counts[out_key] += 1

    def compute(self) -> dict[str, float]:
        """Return averaged ``dapo/*`` diagnostics, or ``{}`` when inactive."""
        return {
            out_key: self._sums[out_key] / float(count)
            for _, out_key in _TELEMETRY_KEYS
            if (count := self._counts[out_key]) > 0
        }

    def reset(self) -> None:
        """Reset all accumulated DAPO diagnostic statistics."""
        for _, out_key in _TELEMETRY_KEYS:
            self._sums[out_key] = 0.0
            self._counts[out_key] = 0
