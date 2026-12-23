"""Multi-Token Prediction (MTP) per-offset and main next-token loss metric."""

from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


def _as_float(value: float | int | Tensor) -> float:
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("mtp_offset_loss")
class MtpOffsetLoss(Metric):
    """Tracks loss at each MTP future offset (n = 1..K) plus the main next-token loss."""

    def __init__(self) -> None:
        """Initialize per-offset loss accumulators."""
        self._offset_sums: dict[int, float] = {}
        self._offset_counts: dict[int, int] = {}
        self._main_sum = 0.0
        self._main_count = 0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest optional ``mtp_per_offset_loss`` dict and optional ``main_loss``."""
        per_offset = batch_outputs.get("mtp_per_offset_loss")
        if isinstance(per_offset, dict):
            for offset, val in per_offset.items():
                key = int(offset)
                self._offset_sums[key] = self._offset_sums.get(key, 0.0) + _as_float(val)
                self._offset_counts[key] = self._offset_counts.get(key, 0) + 1
        main_loss = batch_outputs.get("main_loss")
        if main_loss is not None:
            self._main_sum += _as_float(main_loss)
            self._main_count += 1

    def compute(self) -> dict[str, float]:
        """Return ``{"mtp_offset_loss/<n>": avg, ...}`` (and ``mtp_main_loss`` when provided)."""
        result: dict[str, float] = {}
        for offset in sorted(self._offset_sums):
            count = self._offset_counts[offset]
            if count > 0:
                result[f"mtp_offset_loss/{offset}"] = self._offset_sums[offset] / count
        if self._main_count > 0:
            result["mtp_main_loss"] = self._main_sum / self._main_count
        return result

    def reset(self) -> None:
        """Reset all MTP offset accumulators."""
        self._offset_sums.clear()
        self._offset_counts.clear()
        self._main_sum = 0.0
        self._main_count = 0
