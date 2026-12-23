"""Unit tests for PeakMemory performance metric (docs/specs/llm_pretrain.md §5 M4)."""

import pytest

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.performance.peak_memory import PeakMemory


def test_peak_memory_registry_and_cpu_default() -> None:
    """Requirement: M4 METRICS contract — registered as 'peak_memory', cumulative flag False."""
    assert METRICS.get("peak_memory") is PeakMemory
    metric = METRICS.build({"type": "peak_memory"})
    assert isinstance(metric, Metric)
    assert metric.reset_on_collect is False
    result = metric.compute()
    assert result["peak_memory_mb"] >= 0.0


def test_peak_memory_tracks_maximum_injected_mb_and_resets() -> None:
    """Requirement: M4 PeakMemory — tracks peak MB monotonically until explicit reset."""
    metric = PeakMemory()
    metric.update({"peak_memory_mb": 128.5})
    metric.update({"peak_memory_mb": 512.25})
    metric.update({"peak_memory_mb": 256.0})
    assert metric.compute()["peak_memory_mb"] == pytest.approx(512.25, abs=1e-6)

    metric.reset()
    assert metric.compute()["peak_memory_mb"] == pytest.approx(0.0, abs=1e-6)
