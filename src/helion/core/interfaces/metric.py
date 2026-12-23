"""Abstract base interface for registered Helion metrics."""

from abc import ABC, abstractmethod
from typing import Any


class Metric(ABC):
    """Base interface for all quality, diagnostic, and performance metrics."""

    reset_on_collect: bool = True

    @abstractmethod
    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest one step or batch output dictionary."""

    @abstractmethod
    def compute(self) -> dict[str, float]:
        """Return scalar metric values accumulated since the last reset."""

    @abstractmethod
    def reset(self) -> None:
        """Clear accumulated metric state."""
