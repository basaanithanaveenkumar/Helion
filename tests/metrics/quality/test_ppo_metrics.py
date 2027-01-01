"""Unit tests for ``PpoMetrics`` registration, accumulation, and non-finite filtering."""

import pytest

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.quality.ppo_metrics import PpoMetrics


def test_ppo_metrics_registered_and_subclass() -> None:
    """Verify ``PpoMetrics`` is registered under ``ppo_metrics`` and subclasses ``Metric``."""
    assert METRICS.get("ppo_metrics") is PpoMetrics
    assert issubclass(PpoMetrics, Metric)


def test_ppo_metrics_update_compute_reset_and_skip_nonfinite() -> None:
    """Verify exact scalar means, ``reset()``, and skipping of ``nan``/``inf``/``None``."""
    metric = PpoMetrics()
    assert metric.compute() == {}

    metric.update(
        {
            "loss": 1.0,
            "policy_loss": 0.4,
            "value_loss": 0.6,
            "entropy": 0.8,
            "kl": 0.02,
            "clip_fraction": 0.25,
            "mean_reward": 1.5,
        }
    )
    metric.update(
        {
            "loss": 3.0,
            "policy_loss": float("nan"),
            "value_loss": float("inf"),
            "entropy": float("-inf"),
            "kl": None,
            "clip_fraction": 0.75,
            "mean_reward": 0.5,
        }
    )

    result = metric.compute()
    assert result["ppo/loss"] == pytest.approx(2.0)
    assert result["ppo/policy_loss"] == pytest.approx(0.4)
    assert result["ppo/value_loss"] == pytest.approx(0.6)
    assert result["ppo/entropy"] == pytest.approx(0.8)
    assert result["ppo/kl"] == pytest.approx(0.02)
    assert result["ppo/clip_fraction"] == pytest.approx(0.5)
    assert result["ppo/mean_reward"] == pytest.approx(1.0)

    metric.reset()
    assert metric.compute() == {}
