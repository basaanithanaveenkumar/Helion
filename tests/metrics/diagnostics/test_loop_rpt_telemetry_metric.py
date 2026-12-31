"""Unit tests for LoopRptTelemetryMetric."""

import pytest
import torch

from helion.core.registry import METRICS
from helion.metrics.diagnostics.loop_rpt_telemetry_metric import LoopRptTelemetryMetric


def test_registered_in_metrics() -> None:
    """LoopRptTelemetryMetric is registered under 'loop_rpt_telemetry'."""
    assert METRICS.get("loop_rpt_telemetry") is LoopRptTelemetryMetric


def test_empty_and_irrelevant_updates_return_empty_dict() -> None:
    """Returns {} initially, when irrelevant keys are passed, and after reset()."""
    metric = LoopRptTelemetryMetric()
    assert metric.compute() == {}

    metric.update({"ntp_loss": 1.5, "other": 2.0})
    assert metric.compute() == {}

    metric.update({"loop_rpt_loss": 0.4, "loop_rpt_info_gain_mean": 0.2})
    assert metric.compute() != {}

    metric.reset()
    assert metric.compute() == {}


def test_averages_float_and_tensor_values_into_prefixed_keys() -> None:
    """Averages float and scalar Tensor telemetry values across multiple updates."""
    metric = LoopRptTelemetryMetric()
    metric.update(
        {
            "loop_rpt_loss": 1.0,
            "loop_rpt_info_gain_mean": torch.tensor(0.2),
            "loop_rpt_exit_entropy": 0.8,
            "loop_rpt_exit_kl": torch.tensor(0.1),
            "loop_rpt_expected_loops": 2.0,
            "loop_rpt_positive_gain_rate": torch.tensor(0.5),
        }
    )
    metric.update(
        {
            "loop_rpt_loss": torch.tensor(3.0),
            "loop_rpt_info_gain_mean": 0.6,
            "loop_rpt_exit_entropy": torch.tensor(1.2),
            "loop_rpt_exit_kl": 0.3,
            "loop_rpt_expected_loops": torch.tensor(4.0),
            "loop_rpt_positive_gain_rate": 0.9,
        }
    )

    result = metric.compute()
    assert result["loop_rpt/loss"] == pytest.approx(2.0, abs=1e-6)
    assert result["loop_rpt/info_gain_mean"] == pytest.approx(0.4, abs=1e-6)
    assert result["loop_rpt/exit_entropy"] == pytest.approx(1.0, abs=1e-6)
    assert result["loop_rpt/exit_kl"] == pytest.approx(0.2, abs=1e-6)
    assert result["loop_rpt/expected_loops"] == pytest.approx(3.0, abs=1e-6)
    assert result["loop_rpt/positive_gain_rate"] == pytest.approx(0.7, abs=1e-6)
