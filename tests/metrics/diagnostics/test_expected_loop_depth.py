"""Unit tests for ExpectedLoopDepth diagnostic metric."""

import pytest
import torch

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.diagnostics.expected_loop_depth import ExpectedLoopDepth


def test_expected_loop_depth_registered_and_empty_compute() -> None:
    """ExpectedLoopDepth is registered in METRICS as 'expected_loop_depth'; empty returns {}."""
    assert "expected_loop_depth" in METRICS
    assert METRICS.get("expected_loop_depth") is ExpectedLoopDepth
    metric = METRICS.build({"type": "expected_loop_depth"})
    assert isinstance(metric, Metric)
    assert metric.compute() == {}


def test_expected_loop_depth_running_average_missing_keys_and_reset() -> None:
    """Updates [3.0, 5.0] yield {'expected_loop_depth': 4.0}; missing ignored; reset clears."""
    metric = ExpectedLoopDepth()
    metric.update({})
    metric.update({"loss": 2.0, "expected_loop_depth": None})
    assert metric.compute() == {}

    metric.update({"expected_loop_depth": 3.0})
    metric.update({"expected_loop_depth": torch.tensor(5.0, requires_grad=True)})
    metric.update({"other_metric": 99.0})
    result = metric.compute()
    assert list(result.keys()) == ["expected_loop_depth"]
    assert result["expected_loop_depth"] == pytest.approx(4.0, abs=1e-6)

    metric.reset()
    assert metric.compute() == {}
    metric.update({"expected_loop_depth": 7.5})
    assert metric.compute()["expected_loop_depth"] == pytest.approx(7.5, abs=1e-6)
