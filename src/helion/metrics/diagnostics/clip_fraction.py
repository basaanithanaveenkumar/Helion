"""Rolling gradient-clipping fraction diagnostic metric."""

from collections import deque
from typing import Any

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


@METRICS.register("clip_fraction")
class ClipFraction(Metric):
    """Tracks the rolling share of steps where pre-clip grad norm exceeded ``max_grad_norm``."""

    def __init__(self, max_grad_norm: float = 1.0, window: int = 100) -> None:
        """Validate clipping threshold and rolling window length."""
        if max_grad_norm <= 0.0 or window < 1:
            raise ValueError("max_grad_norm must be > 0 and window >= 1.")
        self.max_grad_norm = max_grad_norm
        self.window = window
        self._clipped: deque[int] = deque(maxlen=window)

    def reset(self) -> None:
        """Clear rolling clip history."""
        self._clipped.clear()

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Record whether the current step triggered gradient clipping."""
        grad_norm = batch_outputs.get("grad_norm")
        if grad_norm is not None:
            self._clipped.append(1 if float(grad_norm) > self.max_grad_norm else 0)

    def compute(self) -> dict[str, float]:
        """Return ``{"optim/clip_fraction": value}`` over the rolling window."""
        if not self._clipped:
            return {}
        return {"optim/clip_fraction": sum(self._clipped) / float(len(self._clipped))}
