"""Diagnostic metric tracking RPT training loss, accuracy, parsing, and sampling."""

from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS

_KEY_MAP: tuple[tuple[str, str], ...] = (
    ("rpt_loss", "rpt/loss"),
    ("rpt_accuracy", "rpt/accuracy"),
    ("rpt_prefix_match_rate", "rpt/prefix_match_rate"),
    ("rpt_boxed_parse_rate", "rpt/boxed_parse_rate"),
    ("rpt_zero_var_group_frac", "rpt/zero_var_group_frac"),
    ("rpt_response_len_mean", "rpt/response_len_mean"),
    ("rpt_kl", "rpt/kl"),
    ("rpt_active_groups", "rpt/active_groups"),
    ("rpt_skipped_step", "rpt/skipped_step"),
)


def _as_float(value: Any) -> float:
    """Convert scalar float or detached Tensor to Python float."""
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("rpt_telemetry")
class RptTelemetryMetric(Metric):
    """Accumulates ``rpt/*`` telemetry from plain batch output dictionaries."""

    def __init__(self) -> None:
        """Initialize running sums and sample counts per RPT telemetry key."""
        self._sums: dict[str, float] = {}
        self._counts: dict[str, int] = {}

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``rpt_*`` keys when present; ignore non-RPT batches."""
        for src_key, dst_key in _KEY_MAP:
            raw_val = batch_outputs.get(src_key)
            if raw_val is None:
                continue
            self._sums[dst_key] = self._sums.get(dst_key, 0.0) + _as_float(raw_val)
            self._counts[dst_key] = self._counts.get(dst_key, 0) + 1

    def compute(self) -> dict[str, float]:
        """Return averaged ``rpt/*`` metrics, or ``{}`` when no RPT step was logged."""
        if not self._counts:
            return {}
        return {key: self._sums[key] / float(count) for key, count in self._counts.items()}

    def reset(self) -> None:
        """Reset accumulated RPT diagnostic statistics."""
        self._sums.clear()
        self._counts.clear()
