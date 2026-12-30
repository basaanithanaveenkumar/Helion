"""Per-loop perplexity quality metric grouped by ``active_loops`` (``k=1..N``)."""

import math
from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


def _as_float(value: float | int | Tensor) -> float:
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("perplexity_by_loop")
class PerplexityByLoop(Metric):
    """Computes ``exp(mean_loss)`` separately for each executed loop count ``k``."""

    def __init__(self, max_exponent: float = 50.0) -> None:
        """Initialize per-loop accumulators with overflow clamp ``max_exponent``."""
        if max_exponent <= 0.0:
            raise ValueError(f"max_exponent must be > 0, got {max_exponent}.")
        self.max_exponent = max_exponent
        self._weighted_loss: dict[int, float] = {}
        self._total_weight: dict[int, float] = {}

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Accumulate CE ``main_loss`` (fallback ``loss``) under bucket ``active_loops``."""
        raw_loss = batch_outputs.get("main_loss")
        if raw_loss is None:
            raw_loss = batch_outputs.get("loss")
        if raw_loss is None:
            return
        raw_k = batch_outputs.get("active_loops")
        if raw_k is None:
            return
        k = int(round(_as_float(raw_k)))
        if k < 1:
            return
        loss_val = _as_float(raw_loss)
        if not math.isfinite(loss_val):
            return
        weight = _as_float(batch_outputs.get("num_tokens", 1.0))
        if weight <= 0.0:
            return
        self._weighted_loss[k] = self._weighted_loss.get(k, 0.0) + loss_val * weight
        self._total_weight[k] = self._total_weight.get(k, 0.0) + weight

    def compute(self) -> dict[str, float]:
        """Return ``{"perplexity/k{k}": exp(mean_loss)}`` for each seen loop count ``k``."""
        out: dict[str, float] = {}
        for k in sorted(self._total_weight):
            total_w = self._total_weight[k]
            if total_w <= 0.0:
                continue
            mean_loss = self._weighted_loss[k] / total_w
            clamped = min(max(mean_loss, -self.max_exponent), self.max_exponent)
            out[f"perplexity/k{k}"] = math.exp(clamped)
        return out

    def reset(self) -> None:
        """Reset all per-loop accumulators."""
        self._weighted_loss.clear()
        self._total_weight.clear()
