"""Current optimizer learning rate diagnostic metric."""

from typing import Any

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


@METRICS.register("learning_rate")
class LearningRate(Metric):
    """Records the most recent learning rate scalar."""

    def __init__(self) -> None:
        """Initialize learning rate tracker."""
        self._last_lr: float | None = None

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest scalar ``lr``."""
        if "lr" in batch_outputs and batch_outputs["lr"] is not None:
            self._last_lr = float(batch_outputs["lr"])

    def compute(self) -> dict[str, float]:
        """Return ``{"learning_rate": lr}`` or ``{}`` if never updated."""
        if self._last_lr is None:
            return {}
        return {"learning_rate": self._last_lr}

    def reset(self) -> None:
        """Clear recorded learning rate."""
        self._last_lr = None
