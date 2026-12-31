"""Unit tests for RptTelemetryMetric."""

from __future__ import annotations

import pytest
import torch

from helion.core.registry import METRICS
from helion.metrics.diagnostics.rpt_telemetry_metric import RptTelemetryMetric


def test_registered_in_metrics_registry() -> None:
    assert METRICS.get("rpt_telemetry") is RptTelemetryMetric


def test_returns_empty_dict_when_no_rpt_keys() -> None:
    metric = RptTelemetryMetric()
    metric.update({"loss": torch.tensor(1.5), "tokens": torch.tensor([1, 2])})
    assert metric.compute() == {}


def test_averages_floats_and_scalar_tensors_and_resets() -> None:
    metric = RptTelemetryMetric()

    metric.update(
        {
            "rpt_loss": 2.0,
            "rpt_accuracy": torch.tensor(0.5),
            "other_metric": 99.0,
        }
    )
    metric.update(
        {
            "rpt_loss": 4.0,
            "rpt_accuracy": torch.tensor(1.0),
        }
    )

    result = metric.compute()
    assert result["rpt/loss"] == pytest.approx(3.0)
    assert result["rpt/accuracy"] == pytest.approx(0.75)
    assert "other_metric" not in result

    metric.reset()
    assert metric.compute() == {}
