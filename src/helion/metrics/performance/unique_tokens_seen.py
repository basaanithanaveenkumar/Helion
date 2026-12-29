"""Cumulative unique training tokens seen counter."""

from typing import Any

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


@METRICS.register("unique_tokens_seen")
class UniqueTokensSeen(Metric):
    """Cumulative count of unique non-pad training tokens processed."""

    reset_on_collect: bool = False

    def __init__(self) -> None:
        """Initialize token counter and optional dataset cap."""
        self._total_tokens: float = 0.0
        self._cap: float | None = None

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Accumulate ``num_tokens`` and record ``dataset_unique_tokens`` cap."""
        tokens = batch_outputs.get("num_tokens")
        if tokens is not None:
            self._total_tokens += float(tokens)
        cap = batch_outputs.get("dataset_unique_tokens")
        if cap is not None and float(cap) > 0:
            self._cap = float(cap)

    def compute(self) -> dict[str, float]:
        """Return ``{"unique_tokens_seen": ...}``; ``{}`` when no cap is known (it would just
        duplicate ``tokens_seen`` for streaming/rolling runs)."""
        if self._cap is None:
            return {}
        unique = (
            min(self._total_tokens, self._cap)
            if self._cap is not None
            else self._total_tokens
        )
        return {"unique_tokens_seen": unique}

    def reset(self) -> None:
        """Reset cumulative token counter and dataset cap."""
        self._total_tokens = 0.0
        self._cap = None
