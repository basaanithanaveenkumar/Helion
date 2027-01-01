"""Unit tests for Helion's DpoMetrics quality metric."""

import math

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.quality.dpo_metrics import DpoMetrics


def test_dpo_metrics_registration_and_subclass() -> None:
    """DpoMetrics is registered at METRICS['dpo_metrics'] and inherits Metric."""
    assert METRICS.get("dpo_metrics") is DpoMetrics
    assert issubclass(DpoMetrics, Metric)


def test_dpo_metrics_update_compute_and_reset() -> None:
    """Exact scalar means across updates and clean state reset."""
    metric = DpoMetrics()
    assert metric.compute() == {}

    metric.update(
        {
            "loss": 1.0,
            "dpo_loss": 0.8,
            "reward_margin": 0.4,
            "reward_accuracy": 1.0,
            "chosen_reward": 0.6,
            "rejected_reward": 0.2,
            "sft_nll": 2.0,
        }
    )
    metric.update(
        {
            "loss": 2.0,
            "dpo_loss": 1.2,
            "reward_margin": 0.8,
            "reward_accuracy": 0.0,
            "chosen_reward": 0.4,
            "rejected_reward": -0.4,
            "sft_nll": 4.0,
        }
    )

    result = metric.compute()
    expected = {
        "dpo/loss": 1.5,
        "dpo/dpo_loss": 1.0,
        "dpo/reward_margin": 0.6,
        "dpo/reward_accuracy": 0.5,
        "dpo/chosen_reward": 0.5,
        "dpo/rejected_reward": -0.1,
        "dpo/sft_nll": 3.0,
    }
    assert set(result.keys()) == set(expected.keys())
    for key, val in expected.items():
        assert math.isclose(result[key], val, rel_tol=1e-9, abs_tol=1e-9)

    metric.reset()
    assert metric.compute() == {}


def test_dpo_metrics_ignores_non_finite_and_none() -> None:
    """NaN, +/-inf, and None values are ignored without corrupting means."""
    metric = DpoMetrics()
    metric.update(
        {
            "loss": float("nan"),
            "dpo_loss": float("inf"),
            "reward_margin": float("-inf"),
            "reward_accuracy": None,
        }
    )
    assert metric.compute() == {}

    metric.update({"loss": 0.5, "reward_accuracy": 1.0})
    metric.update({"loss": float("nan"), "reward_accuracy": float("inf")})
    result = metric.compute()
    assert result == {"dpo/loss": 0.5, "dpo/reward_accuracy": 1.0}
