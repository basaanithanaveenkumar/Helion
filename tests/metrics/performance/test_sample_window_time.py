"""Unit tests for the SampleWindowTime performance metric."""

import pytest

from helion.core.registry import METRICS
from helion.metrics.performance.sample_window_time import SampleWindowTime


def test_sample_window_time_normalizes_and_is_registered() -> None:
    """Metric normalizes elapsed time to window_samples and resets cleanly."""
    metric = METRICS.build({"type": "sample_window_time", "window_samples": 1000})
    assert isinstance(metric, SampleWindowTime)
    assert metric.compute() == {}

    metric.update({"num_samples": 20, "step_time_seconds": 1.0})
    metric.update({"num_samples": 30, "step_time_seconds": 1.5})
    metric.update({"num_samples": 0, "step_time_seconds": 10.0})  # ignored
    metric.update({"num_samples": 10, "step_time_seconds": -1.0})  # ignored
    # 50 samples in 2.5s -> 50.0s per 1000 samples.
    assert metric.compute() == {"sys/time_per_1000_samples_s": pytest.approx(50.0)}

    metric.reset()
    assert metric.compute() == {}


def test_sample_window_time_rejects_invalid_window() -> None:
    """Invalid window_samples raises ValueError."""
    with pytest.raises(ValueError, match="window_samples must be >= 1"):
        SampleWindowTime(window_samples=0)
