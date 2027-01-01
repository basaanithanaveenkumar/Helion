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


def test_per_loop_nll_emits_exact_depths_and_loop_gain_without_phantom_keys() -> None:
    """Round-3: per_loop_nll for k in {1,2,4,6,8} emits exact keys and gain without k3/k5."""
    metric = PerplexityByLoop()
    # Provide fractional active_loops alongside per_loop_nll to prove per_loop_nll takes priority.
    metric.update(
        {
            "per_loop_nll": {
                1: (30.0, 10.0),
                2: (26.0, 10.0),
                4: (22.0, 10.0),
                6: (18.0, 10.0),
            },
            "active_loops": 3.25,
            "main_loss": 2.4,
            "num_tokens": 40.0,
        }
    )
    metric.update(
        {
            "per_loop_nll": {
                1: (10.0, 10.0),
                8: (12.0, 10.0),
            },
            "active_loops": 4.5,
            "main_loss": 1.1,
            "num_tokens": 20.0,
        }
    )

    out = metric.compute()
    expected_losses = {1: 2.0, 2: 2.6, 4: 2.2, 6: 1.8, 8: 1.2}
    expected_keys = (
        {f"perplexity/k{k}" for k in expected_losses}
        | {f"loss_ce/k{k}" for k in expected_losses}
        | {"loop/k1_minus_kmax_loss", "loop/kmax_over_k1_ppl"}
    )
    assert set(out) == expected_keys
    assert "perplexity/k3" not in out and "perplexity/k5" not in out
    assert "loss_ce/k3" not in out and "loss_ce/k5" not in out

    for k, loss_val in expected_losses.items():
        assert out[f"loss_ce/k{k}"] == pytest.approx(loss_val, rel=1e-6)
        assert out[f"perplexity/k{k}"] == pytest.approx(math.exp(loss_val), rel=1e-6)
    assert out["loop/k1_minus_kmax_loss"] == pytest.approx(2.0 - 1.2, rel=1e-6)
    assert out["loop/kmax_over_k1_ppl"] == pytest.approx(
        math.exp(1.2) / math.exp(2.0), rel=1e-6
    )

    metric.reset()
    assert metric.compute() == {}
