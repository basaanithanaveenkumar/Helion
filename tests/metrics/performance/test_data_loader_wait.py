"""Unit tests for DataLoaderWait performance metric (docs/specs/llm_pretrain.md §5 M4)."""

import pytest

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.performance.data_loader_wait import DataLoaderWait


def test_data_loader_wait_registry_and_empty() -> None:
    """Requirement: M4 METRICS contract — registered as 'data_loader_wait'; empty returns {}."""
    assert METRICS.get("data_loader_wait") is DataLoaderWait
    metric = METRICS.build({"type": "data_loader_wait"})
    assert isinstance(metric, Metric)
    assert metric.compute() == {}


def test_data_loader_wait_mean_and_reset() -> None:
    """Requirement: M4 DataLoaderWait — averages data_wait_seconds across steps (abs=1e-7)."""
    metric = DataLoaderWait()
    metric.update({"data_wait_seconds": 0.01})
    metric.update({"data_wait_seconds": 0.03})
    metric.update({"other": 99.0})
    assert metric.compute()["data_loader_wait_seconds"] == pytest.approx(0.02, abs=1e-7)

    metric.reset()
    assert metric.compute() == {}
