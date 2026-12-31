"""Unit tests for GspoTelemetryMetric registration and averaging."""

import pytest
import torch

from helion.core.registry import METRICS
from helion.metrics.diagnostics.gspo_telemetry_metric import GspoTelemetryMetric

EXPECTED_OUTPUT_KEYS = {
    "gspo/loss",
    "gspo/seq_ratio_mean",
    "gspo/seq_ratio_std",
    "gspo/token_ratio_std",
    "gspo/clip_frac",
    "gspo/mean_reward",
    "gspo/kl",
}


def test_gspo_telemetry_metric_registered() -> None:
    """Metric is registered under 'gspo_telemetry' in METRICS."""
    assert METRICS.get("gspo_telemetry") is GspoTelemetryMetric


def test_gspo_telemetry_metric_empty_and_unrelated_updates() -> None:
    """Returns {} before updates or when no gspo_* keys are present."""
    metric = GspoTelemetryMetric()
    assert metric.compute() == {}

    metric.update({"loss": 1.2, "perplexity": 3.3})
    assert metric.compute() == {}


def test_gspo_telemetry_metric_averages_floats_tensors_and_resets() -> None:
    """Averages float and scalar tensor updates, ignores unrelated ones, and resets."""
    metric = GspoTelemetryMetric()

    metric.update(
        {
            "gspo_loss": 0.4,
            "gspo_seq_ratio_mean": 1.0,
            "gspo_seq_ratio_std": 0.01,
            "gspo_token_ratio_std": 0.05,
            "gspo_clip_frac": 0.1,
            "gspo_mean_reward": 0.8,
            "gspo_kl": 0.02,
        }
    )
    # Unrelated update should not affect averages or count.
    metric.update({"train_loss": 99.0})

    metric.update(
        {
            "gspo_loss": torch.tensor(0.8),
            "gspo_seq_ratio_mean": torch.tensor(1.04),
            "gspo_seq_ratio_std": torch.tensor(0.03),
            "gspo_token_ratio_std": torch.tensor(0.15),
            "gspo_clip_frac": torch.tensor(0.3),
            "gspo_mean_reward": torch.tensor(1.2),
            "gspo_kl": torch.tensor(0.06),
        }
    )

    result = metric.compute()
    assert set(result.keys()) == EXPECTED_OUTPUT_KEYS
    assert result["gspo/loss"] == pytest.approx(0.6)
    assert result["gspo/seq_ratio_mean"] == pytest.approx(1.02)
    assert result["gspo/seq_ratio_std"] == pytest.approx(0.02)
    assert result["gspo/token_ratio_std"] == pytest.approx(0.10)
    assert result["gspo/clip_frac"] == pytest.approx(0.2)
    assert result["gspo/mean_reward"] == pytest.approx(1.0)
    assert result["gspo/kl"] == pytest.approx(0.04)

    metric.reset()
    assert metric.compute() == {}
