"""Unit tests for AgenticTelemetryMetric diagnostic accumulator."""

import pytest
import torch

from helion.core.registry import METRICS
from helion.metrics.diagnostics.agentic_telemetry_metric import AgenticTelemetryMetric


def test_registry_and_empty_state() -> None:
    """Requirement: Registered as 'agentic_telemetry' and returns {} when empty or absent."""
    assert METRICS.get("agentic_telemetry") is AgenticTelemetryMetric
    metric = AgenticTelemetryMetric()
    assert metric.compute() == {}

    metric.update({"main_loss": 2.5, "z_loss": 0.01})
    assert metric.compute() == {}


def test_averaging_and_reset_with_floats_and_tensors() -> None:
    """Requirement: Exact averaging across updates (float & scalar Tensor) and reset()."""
    metric = AgenticTelemetryMetric()
    metric.update(
        {
            "agentic_loss": 1.0,
            "agentic_success_rate": 0.5,
            "agentic_turns_mean": 2.0,
            "agentic_obs_masked_frac": 0.4,
            "agentic_tool_call_rate": 1.0,
            "agentic_kl": 0.02,
        }
    )
    metric.update(
        {
            "agentic_loss": torch.tensor(3.0),
            "agentic_success_rate": torch.tensor(1.0),
            "agentic_turns_mean": torch.tensor(4.0),
            "agentic_obs_masked_frac": torch.tensor(0.6),
            "agentic_tool_call_rate": torch.tensor(2.0),
            "agentic_kl": torch.tensor(0.06),
        }
    )
    # Updates without agentic_* keys must be ignored without distorting averages.
    metric.update({"main_loss": 1.0})

    result = metric.compute()
    assert set(result.keys()) == {
        "agentic/loss",
        "agentic/success_rate",
        "agentic/turns_mean",
        "agentic/obs_masked_frac",
        "agentic/tool_call_rate",
        "agentic/kl",
    }
    assert result["agentic/loss"] == pytest.approx(2.0, abs=1e-6)
    assert result["agentic/success_rate"] == pytest.approx(0.75, abs=1e-6)
    assert result["agentic/turns_mean"] == pytest.approx(3.0, abs=1e-6)
    assert result["agentic/obs_masked_frac"] == pytest.approx(0.5, abs=1e-6)
    assert result["agentic/tool_call_rate"] == pytest.approx(1.5, abs=1e-6)
    assert result["agentic/kl"] == pytest.approx(0.04, abs=1e-6)

    metric.reset()
    assert metric.compute() == {}
