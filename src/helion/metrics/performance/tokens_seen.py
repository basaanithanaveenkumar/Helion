"""Cumulative training tokens seen counter."""

from typing import Any

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


@METRICS.register("tokens_seen")
class TokensSeen(Metric):
    """Cumulative count of non-pad training tokens processed."""

    reset_on_collect: bool = False

    def __init__(self) -> None:
        """Initialize token counter to zero."""
        self._total_tokens = 0.0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Add ``num_tokens`` to the cumulative total."""
        tokens = batch_outputs.get("num_tokens")
        if tokens is not None:
            self._total_tokens += float(tokens)

    def compute(self) -> dict[str, float]:
        """Return ``{"tokens_seen": float(total_tokens)}``."""
        return {"tokens_seen": self._total_tokens}

    def reset(self) -> None:
        """Reset cumulative token counter to zero."""
        self._total_tokens = 0.0
