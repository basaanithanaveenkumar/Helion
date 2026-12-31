"""Abstract base interface for deterministic multi-turn agentic RL environments."""

from abc import ABC, abstractmethod
from typing import Any


class AgentEnvironment(ABC):
    """Contract for turn-based tool/search environments used by multi-turn RL rollouts."""

    @abstractmethod
    def reset(self, task: dict[str, Any]) -> str:
        """Reset environment state for ``task`` and return the initial prompt string."""

    @abstractmethod
    def step(self, action: str) -> tuple[str, bool, dict[str, Any]]:
        """Apply one agent ``action`` and return ``(observation, done, info)``."""

    @abstractmethod
    def verify(self) -> float:
        """Return the scalar outcome reward (e.g., ``1.0`` or ``0.0``) for the episode."""
