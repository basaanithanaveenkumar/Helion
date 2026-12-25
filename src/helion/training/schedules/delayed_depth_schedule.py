"""Delayed mixed-depth loop schedule: K=1 warmup, then K in [min_loops, max_loops]."""

import random

from helion.core.registry import SCHEDULES


@SCHEDULES.register("delayed_depth")
class DelayedDepthSchedule:
    """Trains the first ``warmup_fraction`` of steps at ``K=1``, then samples ``K`` uniformly."""

    def __init__(
        self,
        total_steps: int,
        warmup_fraction: float = 0.5,
        min_loops: int = 1,
        max_loops: int = 4,
        seed: int = 42,
    ) -> None:
        """Validate step budget and loop range."""
        if total_steps < 1 or not 0.0 <= warmup_fraction <= 1.0:
            raise ValueError("total_steps >= 1 and 0.0 <= warmup_fraction <= 1.0 required.")
        if min_loops < 1 or max_loops < min_loops:
            raise ValueError(f"Invalid loop range: [{min_loops}, {max_loops}].")
        self.total_steps = total_steps
        self.warmup_steps = int(total_steps * warmup_fraction)
        self.min_loops = min_loops
        self.max_loops = max_loops
        self._rng = random.Random(seed)

    def sample_depth(self, step: int) -> int:
        """Return ``1`` during warmup, otherwise a deterministic sampled depth in ``[min, max]``."""
        if step < self.warmup_steps:
            return 1
        return self._rng.randint(self.min_loops, self.max_loops)
