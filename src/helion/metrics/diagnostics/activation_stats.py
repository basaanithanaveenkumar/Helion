"""Activation RMS and max/RMS outlier ratio diagnostic metric."""

from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


def _as_float(value: float | int | Tensor) -> float:
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("activation_stats")
class ActivationStats(Metric):
    """Tracks per-layer and summary activation RMS and ``max(|x|) / rms(x)``."""

    def __init__(self) -> None:
        """Initialize per-layer activation statistics accumulators."""
        self._rms_sums: dict[int, float] = {}
        self._rms_counts: dict[int, int] = {}
        self._ratio_max: dict[int, float] = {}

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``act_rms`` and ``act_max_over_rms`` per-layer sequences."""
        rms_vals = batch_outputs.get("act_rms")
        if rms_vals is not None:
            seq = rms_vals if isinstance(rms_vals, (list, tuple)) else [rms_vals]
            for idx, item in enumerate(seq):
                self._rms_sums[idx] = self._rms_sums.get(idx, 0.0) + _as_float(item)
                self._rms_counts[idx] = self._rms_counts.get(idx, 0) + 1
        ratio_vals = batch_outputs.get("act_max_over_rms")
        if ratio_vals is not None:
            seq = ratio_vals if isinstance(ratio_vals, (list, tuple)) else [ratio_vals]
            for idx, item in enumerate(seq):
                val = _as_float(item)
                prev = self._ratio_max.get(idx)
                self._ratio_max[idx] = val if prev is None else max(prev, val)

    def compute(self) -> dict[str, float]:
        """Return summary and per-layer ``activation_rms/*`` and ``activation_max_over_rms/*``."""
        result: dict[str, float] = {}
        if self._rms_sums:
            layer_means = [
                self._rms_sums[idx] / self._rms_counts[idx]
                for idx in sorted(self._rms_sums)
                if self._rms_counts[idx] > 0
            ]
            if layer_means:
                result["activation_rms/mean"] = sum(layer_means) / len(layer_means)
                for idx in sorted(self._rms_sums):
                    result[f"activation_rms/layer_{idx}"] = (
                        self._rms_sums[idx] / self._rms_counts[idx]
                    )
        if self._ratio_max:
            result["activation_max_over_rms/max"] = max(self._ratio_max.values())
            for idx in sorted(self._ratio_max):
                result[f"activation_max_over_rms/layer_{idx}"] = self._ratio_max[idx]
        return result

    def reset(self) -> None:
        """Clear accumulated activation statistics."""
        self._rms_sums.clear()
        self._rms_counts.clear()
        self._ratio_max.clear()
