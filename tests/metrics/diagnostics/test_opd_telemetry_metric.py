"""Unit tests for OpdTelemetryMetric."""

from __future__ import annotations

import pytest
import torch

from helion.core.registry import METRICS
from helion.metrics.diagnostics.opd_telemetry_metric import OpdTelemetryMetric


def test_opd_telemetry_metric_registered_in_metrics() -> None:
    """OpdTelemetryMetric is registered under METRICS as 'opd_telemetry'."""
    assert METRICS.get("opd_telemetry") is OpdTelemetryMetric


def test_opd_telemetry_metric_empty_and_irrelevant_batches() -> None:
    """Empty or irrelevant batch_outputs returns {} from compute()."""
    metric = OpdTelemetryMetric()
    assert metric.compute() == {}

    metric.update({"loss": 1.5, "other_key": 0.2})
    assert metric.compute() == {}


def test_opd_telemetry_metric_accumulates_floats_and_tensors_and_resets() -> None:
    """Accumulates and averages float and scalar Tensor telemetry, and resets cleanly."""
    metric = OpdTelemetryMetric()
    metric.update(
        {
            "opd_loss": 1.0,
            "opd_mean_advantage": -0.4,
            "opd_reverse_kl": 0.4,
            "opd_jsd": 0.2,
            "opd_domain_loss_math": 0.8,
            "opd_domain_loss_code": 1.2,
        }
    )
    metric.update(
        {
            "opd_loss": torch.tensor(3.0),
            "opd_mean_advantage": torch.tensor(-0.8),
            "opd_reverse_kl": torch.tensor(0.8),
            "opd_jsd": torch.tensor(0.6),
            "opd_domain_loss_math": torch.tensor(1.6),
            "opd_domain_loss_code": torch.tensor(2.4),
        }
    )

    result = metric.compute()
    assert result["opd/loss"] == pytest.approx(2.0)
    assert result["opd/mean_advantage"] == pytest.approx(-0.6)
    assert result["opd/reverse_kl"] == pytest.approx(0.6)
    assert result["opd/jsd"] == pytest.approx(0.4)
    assert result["opd/domain_loss_math"] == pytest.approx(1.2)
    assert result["opd/domain_loss_code"] == pytest.approx(1.8)

    metric.reset()
    assert metric.compute() == {}
