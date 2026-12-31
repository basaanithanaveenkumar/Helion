"""Unit tests for ReinforceTelemetryMetric registration, accumulation, and reset."""

import pytest
import torch

from helion.core.registry import METRICS
from helion.metrics.diagnostics.reinforce_telemetry_metric import ReinforceTelemetryMetric


def test_registry_resolves_reinforce_telemetry() -> None:
    """METRICS registry resolves 'reinforce_telemetry' to ReinforceTelemetryMetric."""
    assert METRICS.get("reinforce_telemetry") is ReinforceTelemetryMetric


def test_compute_empty_before_updates_and_after_unrelated_keys() -> None:
    """compute() returns {} before any updates and after unrelated batch_outputs."""
    metric = ReinforceTelemetryMetric()
    assert metric.compute() == {}

    metric.update({"unrelated_key": 1.0, "loss": 2.5})
    assert metric.compute() == {}


def test_update_accumulates_floats_and_tensors_and_reset_clears() -> None:
    """update() averages across Python floats and torch scalar tensors; reset() clears state."""
    metric = ReinforceTelemetryMetric()

    metric.update(
        {
            "reinforce_loss": 1.0,
            "reinforce_kl": 0.2,
            "reinforce_mean_reward": 2.0,
            "reinforce_adv_std": 1.0,
            "reinforce_clip_frac": 0.1,
        }
    )
    metric.update(
        {
            "reinforce_loss": torch.tensor(3.0),
            "reinforce_kl": torch.tensor(0.4),
            "reinforce_mean_reward": torch.tensor(4.0),
            "reinforce_adv_std": torch.tensor(0.5),
            "reinforce_clip_frac": torch.tensor(0.3),
        }
    )

    result = metric.compute()
    assert set(result.keys()) == {
        "reinforce/loss",
        "reinforce/kl",
        "reinforce/mean_reward",
        "reinforce/adv_std",
        "reinforce/clip_frac",
    }
    assert result["reinforce/loss"] == pytest.approx(2.0)
    assert result["reinforce/kl"] == pytest.approx(0.3)
    assert result["reinforce/mean_reward"] == pytest.approx(3.0)
    assert result["reinforce/adv_std"] == pytest.approx(0.75)
    assert result["reinforce/clip_frac"] == pytest.approx(0.2)

    metric.reset()
    assert metric.compute() == {}
