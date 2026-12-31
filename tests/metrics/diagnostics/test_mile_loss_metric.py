"""Unit tests for MiLeLossMetric diagnostic accumulator."""

import pytest
import torch

from helion.core.registry import METRICS
from helion.metrics.diagnostics.mile_loss_metric import MiLeLossMetric


def test_registry_and_empty_state() -> None:
    """Requirement: Registered as 'mile_loss' and returns {} before updates or when absent."""
    assert METRICS.get("mile_loss") is MiLeLossMetric
    metric = MiLeLossMetric()
    assert metric.compute() == {}

    metric.update({"main_loss": 2.5, "z_loss": 0.01})
    assert metric.compute() == {}


def test_averaging_and_reset_with_floats_and_tensors() -> None:
    """Requirement: Exact averaging across updates (float & scalar Tensor) and reset()."""
    metric = MiLeLossMetric()
    metric.update(
        {
            "mile_loss": 3.0,
            "mile_entropy_mean": 1.2,
            "mile_weight_mean": 2.2,
        }
    )
    metric.update(
        {
            "mile_loss": torch.tensor(5.0),
            "mile_entropy_mean": torch.tensor(1.8),
            "mile_weight_mean": torch.tensor(2.8),
        }
    )
    # Updates without MiLe keys must be ignored without distorting averages.
    metric.update({"main_loss": 1.0})

    result = metric.compute()
    assert set(result.keys()) == {"mile/loss", "mile/entropy_mean", "mile/weight_mean"}
    assert result["mile/loss"] == pytest.approx(4.0, abs=1e-6)
    assert result["mile/entropy_mean"] == pytest.approx(1.5, abs=1e-6)
    assert result["mile/weight_mean"] == pytest.approx(2.5, abs=1e-6)

    metric.reset()
    assert metric.compute() == {}
