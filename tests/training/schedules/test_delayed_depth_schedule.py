"""Unit tests for DelayedDepthSchedule (K=1 warmup -> mixed depth)."""

import pytest

from helion.core.registry import SCHEDULES
from helion.training.schedules.delayed_depth_schedule import DelayedDepthSchedule


def test_delayed_depth_schedule_warmup_and_sampling() -> None:
    """Returns K=1 for first 50% of steps, then deterministic values in [1, 4]."""
    assert SCHEDULES.get("delayed_depth") is DelayedDepthSchedule
    sched = DelayedDepthSchedule(total_steps=20, warmup_fraction=0.5, min_loops=1, max_loops=4)
    assert all(sched.sample_depth(s) == 1 for s in range(10))
    depths = [sched.sample_depth(s) for s in range(10, 20)]
    assert all(1 <= d <= 4 for d in depths)
    with pytest.raises(ValueError):
        DelayedDepthSchedule(total_steps=0)
