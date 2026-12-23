"""Cumulative estimated training FLOPs (6 * N_active * tokens)."""

from typing import Any

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


@METRICS.register("estimated_flops")
class EstimatedFlops(Metric):
    """Estimates cumulative training compute using ``6 * num_active_params * tokens``."""

    reset_on_collect: bool = False

    def __init__(self, num_active_params: int = 0) -> None:
        """Configure default active parameter count for FLOPs estimation."""
        if num_active_params < 0:
            raise ValueError(f"num_active_params must be >= 0, got {num_active_params}.")
        self.num_active_params = num_active_params
        self._total_flops = 0.0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Add ``6 * num_active_params * num_tokens`` to the cumulative FLOPs total."""
        tokens = batch_outputs.get("num_tokens")
        if tokens is None:
            return
        n_params = int(batch_outputs.get("num_active_params", self.num_active_params))
        if n_params <= 0:
            return
        self._total_flops += 6.0 * float(n_params) * float(tokens)

    def compute(self) -> dict[str, float]:
        """Return ``{"estimated_flops": total_flops}``."""
        return {"estimated_flops": self._total_flops}

    def reset(self) -> None:
        """Reset cumulative FLOPs counter to zero."""
        self._total_flops = 0.0
