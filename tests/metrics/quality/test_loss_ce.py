"""Unit tests for the LossCe quality metric."""

import pytest

from helion.core.registry import METRICS
from helion.metrics.quality.loss_ce import LossCe


def test_loss_ce_accumulates_weighted_ce_and_total_loss() -> None:
    """Computes token-weighted train/loss_ce and averaged train/loss_total, then resets."""
    metric = METRICS.build({"type": "loss_ce"})
    assert isinstance(metric, LossCe)
    assert metric.compute() == {}

    metric.update({"main_loss": 2.0, "loss": 2.5, "num_tokens": 10})
    metric.update({"main_loss": 4.0, "loss": 4.5, "num_tokens": 30})
    metric.update({"main_loss": float("nan"), "loss": float("inf"), "num_tokens": 10})

    out = metric.compute()
    assert out["train/loss_ce"] == pytest.approx(3.5)
    assert out["train/loss_total"] == pytest.approx(3.5)

    metric.reset()
    assert metric.compute() == {}
