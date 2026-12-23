"""NaN/Inf event counter for loss and gradient health monitoring."""

import math
from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


def _is_non_finite(value: Any) -> bool:
    if value is None:
        return False
    val = float(value.detach().item()) if isinstance(value, Tensor) else float(value)
    return not math.isfinite(val)


@METRICS.register("non_finite_count")
class NonFiniteCount(Metric):
    """Counts non-finite (NaN/Inf) loss, gradient, or explicit step events."""

    reset_on_collect: bool = False

    def __init__(self) -> None:
        """Initialize non-finite counter to zero."""
        self._count = 0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Inspect ``loss``, ``grad_norm``, and optional ``non_finite_step`` flag."""
        flagged = bool(batch_outputs.get("non_finite_step", False))
        loss_bad = _is_non_finite(batch_outputs.get("loss"))
        grad_bad = _is_non_finite(batch_outputs.get("grad_norm"))
        if flagged or loss_bad or grad_bad:
            self._count += 1

    def compute(self) -> dict[str, float]:
        """Return ``{"non_finite_count": float(count)}``."""
        return {"non_finite_count": float(self._count)}

    def reset(self) -> None:
        """Reset non-finite counter to zero."""
        self._count = 0
