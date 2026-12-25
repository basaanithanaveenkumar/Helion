"""Valid (non-masked, non-pad) token fraction metric for sequence packing health."""

from typing import Any

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


@METRICS.register("valid_token_fraction")
class ValidTokenFraction(Metric):
    """Tracks the share of batch tokens that contribute to the training loss."""

    def __init__(self) -> None:
        """Initialize running valid and total token counters."""
        self.reset()

    def reset(self) -> None:
        """Clear accumulated token counts."""
        self._valid = 0.0
        self._total = 0.0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Accumulate valid and total element counts from ``loss_mask``."""
        mask = batch_outputs.get("loss_mask")
        if mask is None:
            return
        self._valid += float(mask.sum().item())
        self._total += float(mask.numel())

    def compute(self) -> dict[str, float]:
        """Return ``{"data/valid_token_fraction": value}``."""
        if self._total <= 0.0:
            return {}
        return {"data/valid_token_fraction": self._valid / self._total}
