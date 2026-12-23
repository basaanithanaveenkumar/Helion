"""Unit tests for EstimatedFlops performance metric (docs/specs/llm_pretrain.md §5 M4)."""

import pytest

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.performance.estimated_flops import EstimatedFlops


def test_estimated_flops_registry_and_initial_zero() -> None:
    """Requirement: M4 METRICS contract — registered as 'estimated_flops', cumulative flag False."""
    assert METRICS.get("estimated_flops") is EstimatedFlops
    metric = METRICS.build({"type": "estimated_flops"})
    assert isinstance(metric, Metric)
    assert metric.reset_on_collect is False
    assert metric.compute() == {"estimated_flops": 0.0}


def test_estimated_flops_six_n_tokens_formula() -> None:
    """Requirement: M4 EstimatedFlops — accumulates 6 * num_active_params * tokens (rel=1e-7)."""
    metric = EstimatedFlops(num_active_params=1_000)
    metric.update({"num_tokens": 50})
    metric.update({"num_tokens": 25})
    # 6 * 1000 * 75 = 450,000
    assert metric.compute()["estimated_flops"] == pytest.approx(450_000.0, rel=1e-7)


def test_estimated_flops_batch_active_params_and_reset() -> None:
    """Requirement: M4 EstimatedFlops — supports batch num_active_params when default is 0."""
    metric = EstimatedFlops()
    metric.update({"num_tokens": 100, "num_active_params": 2_000})
    # 6 * 2000 * 100 = 1,200,000
    assert metric.compute()["estimated_flops"] == pytest.approx(1_200_000.0, rel=1e-7)

    metric.reset()
    assert metric.compute()["estimated_flops"] == pytest.approx(0.0, abs=1e-6)
