"""Unit tests for VerifierTelemetryMetric registration and accumulation."""

import pytest
import torch

from helion.core.registry import METRICS
from helion.metrics.diagnostics.verifier_telemetry_metric import VerifierTelemetryMetric


def test_registered_in_metrics_registry() -> None:
    """VerifierTelemetryMetric is registered under METRICS['verifier_telemetry']."""
    assert METRICS.get("verifier_telemetry") is VerifierTelemetryMetric


def test_empty_before_updates_and_when_keys_absent() -> None:
    """compute() returns {} before any updates or when verifier keys are absent."""
    metric = VerifierTelemetryMetric()
    assert metric.compute() == {}

    metric.update({"loss": torch.tensor(1.5), "logits": torch.zeros(2, 4)})
    assert metric.compute() == {}


def test_accumulates_scalars_and_tensors_and_resets() -> None:
    """Accumulates reward, pass_rate, format_ok, is_verifiable, and kl_beta accurately."""
    metric = VerifierTelemetryMetric()
    metric.update(
        {
            "reward": 1.0,
            "pass_rate": 1.0,
            "format_ok": 1.0,
            "is_verifiable": 1.0,
            "recommended_kl_beta": 0.0,
        }
    )
    metric.update(
        {
            "reward": torch.tensor(0.5),
            "pass_rate": torch.tensor(0.0),
            "format_ok": torch.tensor(0.0),
            "is_verifiable": torch.tensor(0.0),
            "recommended_kl_beta": torch.tensor(0.03),
        }
    )

    out = metric.compute()
    assert len(out) >= 4
    assert all(k.startswith("verifier/") for k in out)

    def _find(substr: str) -> float:
        matches = [v for k, v in out.items() if substr in k]
        assert matches, f"Expected key containing {substr!r} in {list(out.keys())}"
        return matches[0]

    assert _find("reward") == pytest.approx(0.75)
    assert _find("pass") == pytest.approx(0.5)
    assert _find("format") == pytest.approx(0.5)
    assert _find("kl") == pytest.approx(0.015)

    metric.reset()
    assert metric.compute() == {}
