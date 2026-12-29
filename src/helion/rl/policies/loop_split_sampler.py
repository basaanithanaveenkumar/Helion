"""Weighted loop-count sampler implementing Dory2.0's 4:1:1:1 RLVR allocation."""

import random
from collections.abc import Mapping


class LoopSplitSampler:
    """Samples loop counts ``k`` according to configured integer weights (default 4:1:1:1)."""

    def __init__(
        self,
        weights: Mapping[int, int] | None = None,
        seed: int = 42,
    ) -> None:
        """Initialize the weighted loop pool; defaults to Dory2.0 ``{4: 4, 3: 1, 2: 1, 1: 1}``."""
        raw = dict(weights) if weights is not None else {4: 4, 3: 1, 2: 1, 1: 1}
        if not raw:
            raise ValueError("LoopSplitSampler weights must be non-empty.")
        for loop_k, weight in raw.items():
            if loop_k < 1 or weight <= 0:
                raise ValueError(
                    f"Invalid loop split entry k={loop_k}, weight={weight}; both must be positive."
                )
        self.weights: dict[int, int] = raw
        self._pool: list[int] = [
            loop_k for loop_k, weight in raw.items() for _ in range(weight)
        ]
        self._rng = random.Random(seed)
        self._cursor = 0

    def sample(self) -> int:
        """Return one loop count ``k`` drawn from the configured weight distribution."""
        if self._cursor == 0:
            self._rng.shuffle(self._pool)
        value = self._pool[self._cursor]
        self._cursor = (self._cursor + 1) % len(self._pool)
        return value

    def allocate_batch(self, batch_size: int) -> list[int]:
        """Return ``batch_size`` loop counts following the exact configured proportions."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        return [self.sample() for _ in range(batch_size)]
