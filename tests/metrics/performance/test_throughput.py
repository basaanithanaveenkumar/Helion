"""Unit tests for Throughput performance metric (docs/specs/llm_pretrain.md §5 M4)."""

import pytest

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.performance.throughput import Throughput


def test_throughput_registry_and_empty_or_zero_time() -> None:
    """Requirement: M4 METRICS contract — registered as 'throughput'; zero time returns {}."""
    assert METRICS.get("throughput") is Throughput
    metric = METRICS.build({"type": "throughput"})
    assert isinstance(metric, Metric)
    assert metric.compute() == {}

    metric.update({"num_tokens": 512, "step_time_seconds": 0.0})
    assert metric.compute() == {}


def test_throughput_tokens_per_sec_and_gpu_hour() -> None:
    """Requirement: M4 Throughput — computes tokens/sec and tokens/GPU-hour (rel=1e-6)."""
    metric = Throughput(num_gpus=2)
    metric.update({"num_tokens": 600, "step_time_seconds": 0.25})
    metric.update({"num_tokens": 400, "step_time_seconds": 0.25})
    # Total: 1000 tokens in 0.5s -> 2000 tok/s -> (2000 * 3600) / 2 GPUs = 3,600,000 tok/GPU-hr
    result = metric.compute()
    assert result["throughput/tokens_per_sec"] == pytest.approx(2000.0, rel=1e-6)
    assert result["throughput/tokens_per_gpu_hour"] == pytest.approx(3_600_000.0, rel=1e-6)


def test_throughput_reset() -> None:
    """Requirement: M4 Throughput — reset clears token and wall-time accumulators."""
    metric = Throughput()
    metric.update({"num_tokens": 100, "step_time_seconds": 0.1})
    assert "throughput/tokens_per_sec" in metric.compute()
    metric.reset()
    assert metric.compute() == {}
