"""Thinking Augmented Pre-training (TPT) offline thought-block formatter."""

import random
from typing import Literal

from helion.core.registry import PROCESSORS


@PROCESSORS.register("tpt_thought_formatter")
class TptThoughtFormatter:
    """Inserts ``<think>{thought}</think>`` blocks for offline TPT augmentation.

    Supports ``"append"`` and ``"prefix"`` placement, a seeded RNG for
    reproducible augmentation probabilities, and cleanly skips empty or
    whitespace-only thoughts.
    """

    def __init__(
        self,
        thought_start: str = "<think>",
        thought_end: str = "</think>",
        placement: Literal["append", "prefix"] = "append",
        augment_prob: float = 1.0,
        seed: int = 42,
    ) -> None:
        """Validate tags, placement mode, and probability, then seed the RNG."""
        if not thought_start or not thought_start.strip():
            raise ValueError("thought_start must be a non-empty string.")
        if not thought_end or not thought_end.strip():
            raise ValueError("thought_end must be a non-empty string.")
        if placement not in ("append", "prefix"):
            raise ValueError(f"placement must be 'append' or 'prefix', got {placement!r}.")
        if isinstance(augment_prob, bool) or not 0.0 <= float(augment_prob) <= 1.0:
            raise ValueError(f"augment_prob must be in [0.0, 1.0], got {augment_prob!r}.")
        if isinstance(seed, bool):
            raise ValueError(f"seed must be an int, not bool, got {seed!r}.")
        self.thought_start = thought_start
        self.thought_end = thought_end
        self.placement = placement
        self.augment_prob = float(augment_prob)
        self.seed = int(seed)
        self._rng = random.Random(self.seed)

    def format(self, text: str, thought: str | None = None) -> str:
        """Return ``text`` augmented with ``{thought_start}{thought}{thought_end}``."""
        if thought is None or not thought.strip():
            return text
        if self.augment_prob <= 0.0:
            return text
        if self.augment_prob < 1.0 and self._rng.random() >= self.augment_prob:
            return text
        block = f"{self.thought_start}{thought.strip()}{self.thought_end}"
        if not text:
            return block
        if self.placement == "prefix":
            return f"{block}\n{text}"
        return f"{text}\n{block}"
