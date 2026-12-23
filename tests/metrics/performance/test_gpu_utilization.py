"""Unit tests for GpuUtilization NVML metric (docs/specs/llm_pretrain.md §5 M4)."""

import pytest

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.performance.gpu_utilization import GpuUtilization


def test_gpu_utilization_registry_and_non_blocking_lifecycle() -> None:
    """Requirement: M4 GpuUtilization — registered and gracefully no-ops/stops without stalling."""
    assert METRICS.get("gpu_utilization") is GpuUtilization
    metric = METRICS.build({"type": "gpu_utilization", "gpu_poll_seconds": 0.05})
    assert isinstance(metric, Metric)
    metric.start()
    metric.start()  # Idempotent start must not spawn duplicate runaway crashes.
    metric.update({})
    result = metric.compute()
    assert isinstance(result, dict)
    metric.stop()
    metric.stop()  # Idempotent stop.


def test_gpu_utilization_injected_samples_and_reset() -> None:
    """Requirement: M4 GpuUtilization — aggregates injected NVML samples and resets cleanly."""
    metric = GpuUtilization(gpu_poll_seconds=2.0)
    metric.update({"gpu_utilization_pct": 70.0, "gpu_memory_used_mb": 4000.0})
    metric.update({"gpu_utilization_pct": 90.0, "gpu_memory_used_mb": 4400.0})
    result = metric.compute()
    assert result["gpu_utilization_pct"] == pytest.approx(80.0, abs=1e-5)
    assert result["gpu_memory_used_mb"] == pytest.approx(4200.0, abs=1e-5)

    metric.reset()
    assert metric.compute() == {}
    metric.stop()
