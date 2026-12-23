"""Diagnostic metric tracking mean expected loop depth for LoopedHelionLM."""

from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


@METRICS.register("expected_loop_depth")
class ExpectedLoopDepth(Metric):
    """Accumulates mean expected recurrent loop iterations per forward pass."""

    def __init__(self) -> None:
        """Initialize running sum and count of expected loop depths."""
        self._sum = 0.0
        self._count = 0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``expected_loop_depth`` (scalar float or Tensor) when present."""
        raw = batch_outputs.get("expected_loop_depth")
        if raw is None:
            return
        val = float(raw.detach().item()) if isinstance(raw, Tensor) else float(raw)
        self._sum += val
        self._count += 1

    def compute(self) -> dict[str, float]:
        """Return ``{"expected_loop_depth": mean}`` or empty dict when never updated."""
        if self._count == 0:
            return {}
        return {"expected_loop_depth": self._sum / float(self._count)}

    def reset(self) -> None:
        """Reset accumulated loop depth statistics."""
        self._sum = 0.0
        self._count = 0
