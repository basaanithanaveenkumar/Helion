"""Peak GPU memory usage metric in megabytes."""

from typing import Any

import torch

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


@METRICS.register("peak_memory")
class PeakMemory(Metric):
    """Tracks peak allocated GPU memory in MB (returns 0.0 on CPU-only hosts)."""

    reset_on_collect: bool = False

    def __init__(self) -> None:
        """Initialize peak memory tracker."""
        self._peak_mb = 0.0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest optional ``peak_memory_mb`` or sample ``torch.cuda.max_memory_allocated``."""
        if "peak_memory_mb" in batch_outputs and batch_outputs["peak_memory_mb"] is not None:
            self._peak_mb = max(self._peak_mb, float(batch_outputs["peak_memory_mb"]))
            return
        if torch.cuda.is_available():
            mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            self._peak_mb = max(self._peak_mb, mb)

    def compute(self) -> dict[str, float]:
        """Return ``{"peak_memory_mb": peak_mb}``."""
        return {"peak_memory_mb": self._peak_mb}

    def reset(self) -> None:
        """Reset peak memory counter."""
        self._peak_mb = 0.0
