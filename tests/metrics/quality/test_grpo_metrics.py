"""Unit tests for ``GrpoMetrics`` registration, accumulation, and non-finite filtering."""

import pytest

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.quality.grpo_metrics import GrpoMetrics


def test_grpo_metrics_registered_and_subclass() -> None:
    """Verify ``GrpoMetrics`` is registered under ``grpo_metrics`` and subclasses ``Metric``."""
    assert METRICS.get("grpo_metrics") is GrpoMetrics
    assert issubclass(GrpoMetrics, Metric)


def test_grpo_metrics_update_compute_reset_and_skip_nonfinite() -> None:
    """Verify exact scalar means, ``reset()``, and skipping of ``nan``/``inf``/``None``."""
    metric = GrpoMetrics()
    assert metric.compute() == {}

    metric.update(
        {
            "loss": 0.5,
            "kl": 0.04,
            "mean_reward": 0.25,
            "ema_pass_rate": 0.6,
            "active_loops": 4.0,
        }
    )
    metric.update(
        {
            "loss": 1.5,
            "kl": float("nan"),
            "mean_reward": float("inf"),
            "ema_pass_rate": float("-inf"),
            "active_loops": None,
        }
    )

    result = metric.compute()
    assert result["grpo/loss"] == pytest.approx(1.0)
    assert result["grpo/kl"] == pytest.approx(0.04)
    assert result["grpo/mean_reward"] == pytest.approx(0.25)
    assert result["grpo/ema_pass_rate"] == pytest.approx(0.6)
    assert result["grpo/active_loops"] == pytest.approx(4.0)

    metric.reset()
    assert metric.compute() == {}
