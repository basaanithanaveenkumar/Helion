"""Diagnostic metric tracking dynamic loop-depth loss weights across training steps."""

from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


def _as_float(value: Any) -> float:
    """Convert scalar float or Tensor (detached) to Python float without warnings."""
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("loop_depth_loss_weight")
class LoopDepthLossWeightMetric(Metric):
    """Accumulates mean and maximum applied loop-depth loss weights per step."""

    def __init__(self) -> None:
        """Initialize running sum, count, and maximum weight accumulators."""
        self._sum = 0.0
        self._count = 0
        self._max = float("-inf")

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``loop_depth_loss_weight`` and optional ``loop_depth_loss_weight_max``."""
        raw_mean = batch_outputs.get("loop_depth_loss_weight")
        if raw_mean is None:
            return
        mean_val = _as_float(raw_mean)
        raw_max = batch_outputs.get("loop_depth_loss_weight_max")
        max_val = _as_float(raw_max) if raw_max is not None else mean_val
        self._sum += mean_val
        self._count += 1
        if max_val > self._max:
            self._max = max_val

    def compute(self) -> dict[str, float]:
        """Return ``loop_depth_loss_weight/mean`` and ``loop_depth_loss_weight/max``, or ``{}``."""
        if self._count == 0:
            return {}
        return {
            "loop_depth_loss_weight/mean": self._sum / float(self._count),
            "loop_depth_loss_weight/max": self._max,
        }

    def reset(self) -> None:
        """Reset all accumulated loop-depth weight statistics."""
        self._sum = 0.0
        self._count = 0
        self._max = float("-inf")
