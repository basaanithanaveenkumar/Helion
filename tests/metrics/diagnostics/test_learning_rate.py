"""Unit tests for LearningRate diagnostic metric (docs/specs/llm_pretrain.md §5 M4)."""

import pytest
import torch

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.diagnostics.learning_rate import LearningRate


def test_learning_rate_registry_and_empty_state() -> None:
    """Requirement: M4 METRICS contract — registered as 'learning_rate'; empty returns {}."""
    assert METRICS.get("learning_rate") is LearningRate
    metric = METRICS.build({"type": "learning_rate"})
    assert isinstance(metric, Metric)
    assert metric.compute() == {}


def test_learning_rate_records_most_recent_value() -> None:
    """Requirement: M4 LearningRate — records latest lr rather than averaging (rel=1e-7)."""
    metric = LearningRate()
    metric.update({"lr": 1e-4})
    metric.update({"lr": torch.tensor(8e-4, dtype=torch.float32)})
    metric.update({"lr": 3e-4})
    metric.update({"loss": 2.0})
    assert metric.compute()["learning_rate"] == pytest.approx(3e-4, rel=1e-7)


def test_learning_rate_reset() -> None:
    """Requirement: M4 LearningRate — reset clears recorded scalar back to empty {}."""
    metric = LearningRate()
    metric.update({"lr": 5e-4})
    assert "learning_rate" in metric.compute()
    metric.reset()
    assert metric.compute() == {}
