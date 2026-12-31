"""Unit tests for OnlineDepthDistillMetric diagnostic metric."""

import pytest
import torch

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.diagnostics.online_depth_distill_metric import OnlineDepthDistillMetric


def test_online_depth_distill_metric_registered_and_empty() -> None:
    """Registered in METRICS as 'online_depth_distill'; empty compute returns {}."""
    assert "online_depth_distill" in METRICS
    assert METRICS.get("online_depth_distill") is OnlineDepthDistillMetric
    metric = METRICS.build({"type": "online_depth_distill"})
    assert isinstance(metric, Metric)
    assert metric.compute() == {}


def test_online_depth_distill_metric_averages_ignores_missing_and_resets() -> None:
    """Averages all 4 online distillation keys, ignores missing/None, and clears on reset."""
    metric = OnlineDepthDistillMetric()
    metric.update({})
    metric.update({"online_distill_kl": None, "other": 1.0})
    assert metric.compute() == {}

    metric.update(
        {
            "online_distill_kl": 0.4,
            "online_distill_accept_frac": 0.5,
            "online_distill_loss_improv_pct": 10.0,
            "online_distill_ppl_improv_pct": 20.0,
        }
    )
    metric.update(
        {
            "online_distill_kl": torch.tensor(0.8, requires_grad=True),
            "online_distill_accept_frac": torch.tensor(1.0),
            "online_distill_loss_improv_pct": 14.0,
            "online_distill_ppl_improv_pct": 30.0,
        }
    )
    result = metric.compute()
    assert result == {
        "online_distill/kl_loss": pytest.approx(0.6, abs=1e-6),
        "online_distill/accept_frac": pytest.approx(0.75, abs=1e-6),
        "online_distill/loss_improv_pct": pytest.approx(12.0, abs=1e-6),
        "online_distill/ppl_improv_pct": pytest.approx(25.0, abs=1e-6),
    }

    metric.reset()
    assert metric.compute() == {}
