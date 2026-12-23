"""DataLoader stall/wait time performance metric."""

from typing import Any

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


@METRICS.register("data_loader_wait")
class DataLoaderWait(Metric):
    """Tracks average wall-clock seconds spent waiting on the DataLoader per step."""

    def __init__(self) -> None:
        """Initialize wait-time accumulator."""
        self._wait_sum = 0.0
        self._count = 0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``data_wait_seconds``."""
        wait = batch_outputs.get("data_wait_seconds")
        if wait is None:
            return
        self._wait_sum += float(wait)
        self._count += 1

    def compute(self) -> dict[str, float]:
        """Return ``{"data_loader_wait_seconds": mean_wait}`` or ``{}`` if empty."""
        if self._count <= 0:
            return {}
        return {"data_loader_wait_seconds": self._wait_sum / self._count}

    def reset(self) -> None:
        """Reset wait-time accumulator."""
        self._wait_sum = 0.0
        self._count = 0
