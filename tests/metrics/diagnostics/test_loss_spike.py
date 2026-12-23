"""Unit tests for LossSpike diagnostic metric (docs/specs/llm_pretrain.md §5 M4)."""

import pytest

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.diagnostics.loss_spike import LossSpike


def test_loss_spike_registry_and_cumulative_flag() -> None:
    """Requirement: M4 METRICS contract — registered as 'loss_spike', reset_on_collect is False."""
    assert METRICS.get("loss_spike") is LossSpike
    metric = METRICS.build({"type": "loss_spike", "spike_factor": 3.0})
    assert isinstance(metric, Metric)
    assert metric.reset_on_collect is False


def test_loss_spike_warmup_detection_and_recovery() -> None:
    """Requirement: M4 LossSpike — detects finite loss > spike_factor * ema_loss after warmup."""
    metric = LossSpike(spike_factor=3.0, ema_decay=0.9, warmup_steps=4)
    # Warmup steps: early fluctuation must not trigger spike during warmup.
    for loss_val in (2.5, 2.0, 2.0, 2.0):
        metric.update({"loss": loss_val})
    assert metric.compute()["loss_spike"] == pytest.approx(0.0, abs=1e-6)
    assert metric.compute()["loss_spike_count"] == pytest.approx(0.0, abs=1e-6)

    # Post-warmup spike (10.0 > 3.0 * ~2.0).
    metric.update({"loss": 10.0})
    spiked = metric.compute()
    assert spiked["loss_spike"] == pytest.approx(1.0, abs=1e-6)
    assert spiked["loss_spike_count"] == pytest.approx(1.0, abs=1e-6)

    # Recovery step: current flag clears to 0.0 while cumulative spike_count stays 1.0.
    metric.update({"loss": 2.0})
    recovered = metric.compute()
    assert recovered["loss_spike"] == pytest.approx(0.0, abs=1e-6)
    assert recovered["loss_spike_count"] == pytest.approx(1.0, abs=1e-6)


def test_loss_spike_ignores_non_finite_and_resets() -> None:
    """Requirement: M4 LossSpike — ignores non-finite loss without corrupting EMA; resets."""
    metric = LossSpike(spike_factor=2.5, ema_decay=0.9, warmup_steps=2)
    metric.update({"loss": 1.0})
    metric.update({"loss": 1.0})
    metric.update({"loss": float("nan")})
    metric.update({"loss": float("inf")})
    assert metric.compute()["loss_spike_count"] == pytest.approx(0.0, abs=1e-6)

    metric.update({"loss": 4.0})
    assert metric.compute()["loss_spike_count"] == pytest.approx(1.0, abs=1e-6)
    metric.reset()
    assert metric.compute()["loss_spike_count"] == pytest.approx(0.0, abs=1e-6)
