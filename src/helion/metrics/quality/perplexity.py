"""Perplexity quality metric derived from accumulated cross-entropy loss."""

import math
from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


def _as_float(value: float | int | Tensor) -> float:
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("perplexity")
class Perplexity(Metric):
    """Computes ``exp(mean_loss)`` over accumulated steps."""

    def __init__(self, max_exponent: float = 50.0) -> None:
        """Initialize perplexity accumulator with overflow clamp ``max_exponent``."""
        if max_exponent <= 0.0:
            raise ValueError(f"max_exponent must be > 0, got {max_exponent}.")
        self.max_exponent = max_exponent
        self._weighted_loss = 0.0
        self._total_weight = 0.0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Accumulate cross-entropy ``main_loss`` (fallback ``loss``) weighted by ``num_tokens``."""
        raw_loss = batch_outputs.get("main_loss")
        if raw_loss is None:
            raw_loss = batch_outputs.get("loss")
        if raw_loss is None:
            return
        loss_val = _as_float(raw_loss)
        if not math.isfinite(loss_val):
            return
        weight = _as_float(batch_outputs.get("num_tokens", 1.0))
        if weight <= 0.0:
            return
        self._weighted_loss += loss_val * weight
        self._total_weight += weight

    def compute(self) -> dict[str, float]:
        """Return ``{"perplexity": exp(mean_loss)}`` or ``{}`` if empty."""
        if self._total_weight <= 0.0:
            return {}
        mean_loss = self._weighted_loss / self._total_weight
        clamped = min(max(mean_loss, -self.max_exponent), self.max_exponent)
        return {"perplexity": math.exp(clamped)}

    def reset(self) -> None:
        """Reset accumulated loss and token counts."""
        self._weighted_loss = 0.0
        self._total_weight = 0.0
