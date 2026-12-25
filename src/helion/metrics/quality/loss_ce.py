"""Next-token cross-entropy and total training loss quality metric."""

import math
from typing import Any

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


@METRICS.register("loss_ce")
class LossCe(Metric):
    """Tracks token-weighted cross-entropy (``loss_ce``) and total training loss."""

    def __init__(self) -> None:
        """Initialize loss and token weight accumulators."""
        self._ce_sum = 0.0
        self._total_sum = 0.0
        self._ce_weight = 0.0
        self._total_count = 0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``main_loss`` / ``loss`` weighted by optional ``num_tokens``."""
        main_loss = batch_outputs.get("main_loss")
        if main_loss is not None and math.isfinite(float(main_loss)):
            weight = float(batch_outputs.get("num_tokens", 1.0))
            if weight > 0.0:
                self._ce_sum += float(main_loss) * weight
                self._ce_weight += weight
        total_loss = batch_outputs.get("loss")
        if total_loss is not None and math.isfinite(float(total_loss)):
            self._total_sum += float(total_loss)
            self._total_count += 1

    def compute(self) -> dict[str, float]:
        """Return ``{"train/loss_ce": ..., "train/loss_total": ...}`` for populated sums."""
        out: dict[str, float] = {}
        if self._ce_weight > 0.0:
            out["train/loss_ce"] = self._ce_sum / self._ce_weight
        if self._total_count > 0:
            out["train/loss_total"] = self._total_sum / float(self._total_count)
        return out

    def reset(self) -> None:
        """Reset accumulated loss sums and counters."""
        self._ce_sum = 0.0
        self._total_sum = 0.0
        self._ce_weight = 0.0
        self._total_count = 0
