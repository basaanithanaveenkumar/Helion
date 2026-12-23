"""Unit tests for NonFiniteCount diagnostic metric (docs/specs/llm_pretrain.md §5 M4)."""

import pytest
import torch

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.diagnostics.non_finite_count import NonFiniteCount


def test_non_finite_count_registry_and_initial_zero() -> None:
    """Requirement: M4 METRICS — registered as 'non_finite_count', cumulative flag False."""
    assert METRICS.get("non_finite_count") is NonFiniteCount
    metric = METRICS.build({"type": "non_finite_count"})
    assert isinstance(metric, Metric)
    assert metric.reset_on_collect is False
    assert metric.compute() == {"non_finite_count": 0.0}


def test_non_finite_count_detects_nan_inf_and_explicit_flag() -> None:
    """Requirement: M4 NonFiniteCount — increments on NaN loss, Inf grad_norm, non_finite_step."""
    metric = NonFiniteCount()
    metric.update({"loss": 2.5, "grad_norm": 1.1})
    assert metric.compute()["non_finite_count"] == pytest.approx(0.0, abs=1e-6)

    metric.update({"loss": float("nan"), "grad_norm": 1.0})
    assert metric.compute()["non_finite_count"] == pytest.approx(1.0, abs=1e-6)

    metric.update({"loss": 2.0, "grad_norm": torch.tensor(float("inf"))})
    assert metric.compute()["non_finite_count"] == pytest.approx(2.0, abs=1e-6)

    metric.update({"loss": 2.0, "grad_norm": 0.5, "non_finite_step": True})
    assert metric.compute()["non_finite_count"] == pytest.approx(3.0, abs=1e-6)


def test_non_finite_count_reset() -> None:
    """Requirement: M4 NonFiniteCount — explicit reset zeroes cumulative count."""
    metric = NonFiniteCount()
    metric.update({"loss": float("-inf")})
    assert metric.compute()["non_finite_count"] == pytest.approx(1.0, abs=1e-6)
    metric.reset()
    assert metric.compute()["non_finite_count"] == pytest.approx(0.0, abs=1e-6)
