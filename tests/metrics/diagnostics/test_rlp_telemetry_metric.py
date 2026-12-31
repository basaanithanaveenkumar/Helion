"""Unit tests for RlpTelemetryMetric registration, accumulation, and reset."""

import pytest

from helion.core.registry import METRICS
from helion.metrics.diagnostics.rlp_telemetry_metric import RlpTelemetryMetric


def test_rlp_telemetry_metric_registered_in_metrics() -> None:
    """'rlp_telemetry' is registered in METRICS and resolves to RlpTelemetryMetric."""
    assert METRICS.get("rlp_telemetry") is RlpTelemetryMetric


def test_rlp_telemetry_metric_empty_and_ignores_non_rlp_batches() -> None:
    """Returns {} before any RLP update and ignores batches without rlp_loss."""
    metric = RlpTelemetryMetric()
    assert metric.compute() == {}

    metric.update({"loss": 1.23, "grad_norm": 0.5})
    assert metric.compute() == {}


def test_rlp_telemetry_metric_averages_steps_and_resets() -> None:
    """Averages RLP telemetry keys across steps and clears state on reset()."""
    metric = RlpTelemetryMetric()

    metric.update(
        {
            "rlp_loss": 1.0,
            "rlp_info_gain_mean": 0.2,
            "rlp_positive_gain_rate": 0.6,
            "rlp_thought_len_mean": 10.0,
            "rlp_truncation_rate": 0.0,
            "rlp_thought_entropy": 2.0,
            "rlp_kl": 0.01,
            "rlp_ntp_loss": 3.0,
        }
    )
    metric.update(
        {
            "rlp_loss": 3.0,
            "rlp_info_gain_mean": 0.6,
            "rlp_positive_gain_rate": 0.8,
            "rlp_thought_len_mean": 20.0,
            "rlp_truncation_rate": 0.5,
            "rlp_thought_entropy": 4.0,
            "rlp_kl": 0.03,
            "rlp_ntp_loss": 5.0,
        }
    )

    result = metric.compute()
    assert result["rlp/loss"] == pytest.approx(2.0)
    assert result["rlp/info_gain_mean"] == pytest.approx(0.4)
    assert result["rlp/positive_gain_rate"] == pytest.approx(0.7)
    assert result["rlp/thought_len_mean"] == pytest.approx(15.0)
    assert result["rlp/truncation_rate"] == pytest.approx(0.25)
    assert result["rlp/thought_entropy"] == pytest.approx(3.0)
    assert result["rlp/kl"] == pytest.approx(0.02)
    assert result["rlp/ntp_loss"] == pytest.approx(4.0)

    metric.reset()
    assert metric.compute() == {}
