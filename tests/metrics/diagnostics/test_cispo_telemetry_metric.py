"""Unit tests for CispoTelemetryMetric."""

from __future__ import annotations

import pytest
import torch

from helion.core.registry import METRICS
from helion.metrics.diagnostics.cispo_telemetry_metric import CispoTelemetryMetric


def test_cispo_telemetry_metric_registered_in_metrics_registry() -> None:
    """CispoTelemetryMetric is registered under METRICS as 'cispo_telemetry'."""
    assert METRICS.get("cispo_telemetry") is CispoTelemetryMetric


def test_cispo_telemetry_metric_empty_and_missing_key_returns_empty_dict() -> None:
    """compute() returns {} before any updates or when cispo_loss is absent."""
    metric = CispoTelemetryMetric()
    assert metric.compute() == {}

    metric.update({"loss": 1.23, "cispo_kl": 0.05})
    assert metric.compute() == {}


def test_cispo_telemetry_metric_averages_floats_and_detached_tensors() -> None:
    """update() averages all cispo/* keys across Python floats and detached Tensors."""
    metric = CispoTelemetryMetric()
    metric.update(
        {
            "cispo_loss": 1.0,
            "cispo_kl": 0.02,
            "cispo_mean_reward": 0.5,
            "cispo_clipped_token_frac": 0.2,
            "cispo_exploration_grad_alive_frac": 1.0,
            "cispo_mean_ratio": 1.1,
        }
    )
    metric.update(
        {
            "cispo_loss": torch.tensor(3.0),
            "cispo_kl": torch.tensor(0.06),
            "cispo_mean_reward": torch.tensor(1.5),
            "cispo_clipped_token_frac": torch.tensor(0.4),
            "cispo_exploration_grad_alive_frac": torch.tensor(0.0),
            "cispo_mean_ratio": torch.tensor(1.3),
        }
    )

    result = metric.compute()
    assert result["cispo/loss"] == pytest.approx(2.0, abs=1e-6)
    assert result["cispo/kl"] == pytest.approx(0.04, abs=1e-6)
    assert result["cispo/mean_reward"] == pytest.approx(1.0, abs=1e-6)
    assert result["cispo/clipped_token_frac"] == pytest.approx(0.3, abs=1e-6)
    assert result["cispo/exploration_grad_alive_frac"] == pytest.approx(0.5, abs=1e-6)
    assert result["cispo/mean_ratio"] == pytest.approx(1.2, abs=1e-6)


def test_cispo_telemetry_metric_reset_clears_state() -> None:
    """reset() clears all accumulated samples so compute() returns {}."""
    metric = CispoTelemetryMetric()
    metric.update(
        {
            "cispo_loss": 0.5,
            "cispo_kl": 0.0,
            "cispo_mean_reward": 1.0,
            "cispo_clipped_token_frac": 0.1,
            "cispo_exploration_grad_alive_frac": 1.0,
            "cispo_mean_ratio": 1.05,
        }
    )
    assert metric.compute() != {}

    metric.reset()
    assert metric.compute() == {}
