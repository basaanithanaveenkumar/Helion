"""Unit tests for ``PerplexityByLoop``."""

import math

import pytest

from helion.core.registry import METRICS
from helion.metrics.quality.perplexity_by_loop import PerplexityByLoop


def test_registered_in_metrics_registry() -> None:
    assert "perplexity_by_loop" in METRICS


def test_accumulates_token_weighted_perplexity_per_loop() -> None:
    metric = PerplexityByLoop()
    metric.update({"loss": 2.0, "num_tokens": 10.0, "active_loops": 1.0})
    metric.update({"loss": 4.0, "num_tokens": 10.0, "active_loops": 1.0})
    metric.update({"loss": 1.0, "num_tokens": 5.0, "active_loops": 4.0})
    metric.update({"loss": 3.0, "num_tokens": 5.0})  # ignored: no active_loops
    out = metric.compute()
    assert set(out) == {"perplexity/k1", "perplexity/k4"}
    assert out["perplexity/k1"] == pytest.approx(math.exp(3.0))
    assert out["perplexity/k4"] == pytest.approx(math.exp(1.0))
    metric.reset()
    assert metric.compute() == {}


def test_clamps_overflow_and_skips_non_finite_losses() -> None:
    metric = PerplexityByLoop(max_exponent=10.0)
    metric.update({"loss": float("nan"), "num_tokens": 4.0, "active_loops": 2.0})
    metric.update({"loss": 100.0, "num_tokens": 4.0, "active_loops": 3.0})
    out = metric.compute()
    assert set(out) == {"perplexity/k3"}
    assert out["perplexity/k3"] == pytest.approx(math.exp(10.0))


def test_perplexity_by_loop_prefers_main_loss_and_falls_back_to_loss() -> None:
    """PerplexityByLoop prefers main_loss per bucket and falls back to loss when absent/None."""
    metric = PerplexityByLoop()
    metric.update({"main_loss": 2.0, "loss": 4.0, "num_tokens": 8.0, "active_loops": 1.0})
    metric.update({"main_loss": None, "loss": 1.5, "num_tokens": 8.0, "active_loops": 2.0})
    metric.update({"loss": 3.0, "num_tokens": 8.0, "active_loops": 4.0})
    out = metric.compute()
    assert out["perplexity/k1"] == pytest.approx(math.exp(2.0), rel=1e-6)
    assert out["perplexity/k2"] == pytest.approx(math.exp(1.5), rel=1e-6)
    assert out["perplexity/k4"] == pytest.approx(math.exp(3.0), rel=1e-6)
