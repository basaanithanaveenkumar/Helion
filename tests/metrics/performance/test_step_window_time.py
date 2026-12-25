"""Unit tests for the StepWindowTime performance metric."""

import pytest

from helion.core.registry import METRICS
from helion.metrics.performance.step_window_time import StepWindowTime


def test_step_window_time_accumulates_resets_and_is_registered() -> None:
    """Metric accumulates positive step durations, emits configured key, and resets cleanly."""
    metric = METRICS.build({"type": "step_window_time", "window_steps": 2000})
    assert isinstance(metric, StepWindowTime)
    assert metric.compute() == {}

    metric.update({"step_time_seconds": 1.25})
    metric.update({"step_time_seconds": 0.75})
    metric.update({"step_time_seconds": -5.0})  # ignored
    metric.update({})  # ignored
    assert metric.compute() == {"sys/time_per_2000_steps_s": pytest.approx(2.0)}

    metric.reset()
    assert metric.compute() == {}


def test_step_window_time_rejects_non_positive_window() -> None:
    """Invalid window_steps raises ValueError."""
    with pytest.raises(ValueError, match="window_steps must be >= 1"):
        StepWindowTime(window_steps=0)
