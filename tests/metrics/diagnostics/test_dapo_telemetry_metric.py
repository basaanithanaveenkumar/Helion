"""Unit tests for DapoTelemetryMetric."""

import pytest

from helion.core.registry import METRICS
from helion.metrics.diagnostics.dapo_telemetry_metric import DapoTelemetryMetric


def test_registered_in_metrics_registry() -> None:
    """DapoTelemetryMetric is registered under 'dapo_telemetry'."""
    assert "dapo_telemetry" in METRICS
    metric = METRICS.build({"type": "dapo_telemetry"})
    assert isinstance(metric, DapoTelemetryMetric)


def test_ignores_non_dapo_batches_and_returns_empty() -> None:
    """Batches without DAPO keys are ignored and compute() returns {}."""
    metric = DapoTelemetryMetric()
    assert metric.compute() == {}

    metric.update({"loss": 1.5, "grad_norm": 0.4})
    assert metric.compute() == {}


def test_accumulates_and_averages_dapo_keys() -> None:
    """Multiple DAPO updates are averaged into dapo/* keys."""
    metric = DapoTelemetryMetric()
    batch_1 = {
        "dapo_loss": 0.4,
        "dapo_mean_reward": 0.2,
        "dapo_kl": 0.02,
        "dapo_clip_low_frac": 0.1,
        "dapo_clip_high_frac": 0.05,
        "dapo_zero_var_frac": 0.25,
        "dapo_overlong_penalty_mean": -0.2,
        "dapo_kept_groups": 3.0,
        "dapo_skipped_step": 0.0,
    }
    batch_2 = {
        "dapo_loss": 0.8,
        "dapo_mean_reward": 0.6,
        "dapo_kl": 0.06,
        "dapo_clip_low_frac": 0.3,
        "dapo_clip_high_frac": 0.15,
        "dapo_zero_var_frac": 0.75,
        "dapo_overlong_penalty_mean": -0.4,
        "dapo_kept_groups": 1.0,
        "dapo_skipped_step": 1.0,
    }

    metric.update(batch_1)
    metric.update({"unrelated": 99.0})
    metric.update(batch_2)

    out = metric.compute()
    assert out == {
        "dapo/loss": pytest.approx(0.6),
        "dapo/mean_reward": pytest.approx(0.4),
        "dapo/kl": pytest.approx(0.04),
        "dapo/clip_low_frac": pytest.approx(0.2),
        "dapo/clip_high_frac": pytest.approx(0.1),
        "dapo/zero_var_frac": pytest.approx(0.5),
        "dapo/overlong_penalty_mean": pytest.approx(-0.3),
        "dapo/kept_groups": pytest.approx(2.0),
        "dapo/skipped_step": pytest.approx(0.5),
    }


def test_reset_clears_state() -> None:
    """reset() clears accumulated state so compute() returns {} again."""
    metric = DapoTelemetryMetric()
    metric.update(
        {
            "dapo_loss": 0.5,
            "dapo_mean_reward": 0.1,
            "dapo_kl": 0.0,
            "dapo_clip_low_frac": 0.0,
            "dapo_clip_high_frac": 0.0,
            "dapo_zero_var_frac": 0.0,
            "dapo_overlong_penalty_mean": 0.0,
            "dapo_kept_groups": 4.0,
            "dapo_skipped_step": 0.0,
        }
    )
    assert metric.compute() != {}

    metric.reset()
    assert metric.compute() == {}
