"""Unit tests for ScaleRlTelemetryMetric."""

from __future__ import annotations

import pytest
import torch

from helion.core.registry import METRICS
from helion.metrics.diagnostics.scale_rl_telemetry_metric import ScaleRlTelemetryMetric


def test_scale_rl_telemetry_metric_is_registered() -> None:
    """ScaleRlTelemetryMetric is registered in METRICS under 'scale_rl_telemetry'."""
    assert "scale_rl_telemetry" in METRICS
    assert METRICS.get("scale_rl_telemetry") is ScaleRlTelemetryMetric


def test_scale_rl_telemetry_metric_empty_and_unrelated_inputs() -> None:
    """Returns {} initially and when only unrelated keys are passed."""
    metric = ScaleRlTelemetryMetric()
    assert metric.compute() == {}

    metric.update({"loss": 1.23, "other_key": 4.56})
    assert metric.compute() == {}


def test_scale_rl_telemetry_metric_accumulates_floats_and_tensors() -> None:
    """Accumulates float and tensor telemetry fields into averaged scale_rl/* keys."""
    metric = ScaleRlTelemetryMetric()

    metric.update(
        {
            "scale_rl_r0": 0.10,
            "scale_rl_asymptote_a": 0.80,
            "scale_rl_c_mid": 100.0,
            "scale_rl_slope_b": 1.0,
            "scale_rl_r_squared": 0.96,
            "scale_rl_kl_coeff": 0.01,
            "scale_rl_stage_index": 1.0,
        }
    )
    metric.update(
        {
            "scale_rl_r0": torch.tensor(0.20),
            "scale_rl_asymptote_a": torch.tensor(0.90),
            "scale_rl_c_mid": torch.tensor(200.0),
            "scale_rl_slope_b": torch.tensor(1.4),
            "scale_rl_r_squared": torch.tensor(0.98),
            "scale_rl_kl_coeff": torch.tensor(0.03),
            "scale_rl_stage_index": torch.tensor(3.0),
        }
    )

    result = metric.compute()
    assert result["scale_rl/r0"] == pytest.approx(0.15)
    assert result["scale_rl/asymptote_a"] == pytest.approx(0.85)
    assert result["scale_rl/c_mid"] == pytest.approx(150.0)
    assert result["scale_rl/slope_b"] == pytest.approx(1.2)
    assert result["scale_rl/r_squared"] == pytest.approx(0.97)
    assert result["scale_rl/kl_coeff"] == pytest.approx(0.02)
    assert result["scale_rl/stage_index"] == pytest.approx(2.0)


def test_scale_rl_telemetry_metric_ignores_none_and_bool() -> None:
    """None and bool values are ignored without affecting averages."""
    metric = ScaleRlTelemetryMetric()
    metric.update(
        {
            "scale_rl_r0": None,
            "scale_rl_asymptote_a": True,
            "scale_rl_c_mid": False,
        }
    )
    assert metric.compute() == {}

    metric.update({"scale_rl_r0": 0.25, "scale_rl_asymptote_a": None})
    metric.update({"scale_rl_r0": True})
    result = metric.compute()
    assert result == {"scale_rl/r0": pytest.approx(0.25)}


def test_scale_rl_telemetry_metric_reset_clears_state() -> None:
    """reset() clears accumulated values back to {}."""
    metric = ScaleRlTelemetryMetric()
    metric.update({"scale_rl_r0": 0.12, "scale_rl_kl_coeff": 0.01})
    assert metric.compute() != {}

    metric.reset()
    assert metric.compute() == {}
