"""Unit tests for LoopHealth diagnostic metric."""

import math

import pytest
import torch

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.diagnostics.loop_health import LoopHealth


def test_loop_health_registered_and_noop_on_non_looped_outputs() -> None:
    """LoopHealth is registered under 'loop_health' and returns {} on non-looped outputs."""
    assert "loop_health" in METRICS
    assert METRICS.get("loop_health") is LoopHealth
    metric = METRICS.build({"type": "loop_health"})
    assert isinstance(metric, Metric)
    assert metric.compute() == {}

    metric.update({"loss": 2.1, "main_loss": 2.0, "num_tokens": 32.0})
    assert metric.compute() == {}


def test_loop_health_aggregates_probe_fields_and_per_loop_mtp_loss_and_resets() -> None:
    """Aggregates LoopHealthProbe max/mean scalars and per_loop_mtp_loss -> loss/ppl by loop."""
    metric = LoopHealth()
    metric.update(
        {
            "loop/act_rms_max": 1.5,
            "loop/state_delta_norm_max": torch.tensor(0.4),
            "loop/dead_grad_count": 0.0,
            "loop/is_blowing_up": 0.0,
            "loop/head_grad_norm": 2.0,
            "loop/adapter_grad_norm": torch.tensor(0.2),
            "per_loop_mtp_loss": {1: 3.0, 2: 2.0},
        }
    )
    metric.update(
        {
            "loop/act_rms_max": 2.5,
            "loop/state_delta_norm_max": 0.3,
            "loop/dead_grad_count": 1.0,
            "loop/is_blowing_up": 1.0,
            "loop/head_grad_norm": 4.0,
            "loop/adapter_grad_norm": 0.6,
            "per_loop_mtp_loss": {1: 2.0, 4: 1.5},
        }
    )

    out = metric.compute()
    assert out["loop/act_rms_max"] == pytest.approx(2.5)
    assert out["loop/state_delta_norm_max"] == pytest.approx(0.4)
    assert out["loop/dead_grad_count"] == pytest.approx(1.0)
    assert out["loop/is_blowing_up"] == pytest.approx(1.0)
    assert out["loop/head_grad_norm"] == pytest.approx(3.0)
    assert out["loop/adapter_grad_norm"] == pytest.approx(0.4)
    assert out["mtp/loss_by_loop/k1"] == pytest.approx(2.5)
    assert out["mtp/ppl_by_loop/k1"] == pytest.approx(math.exp(2.5))
    assert out["mtp/loss_by_loop/k2"] == pytest.approx(2.0)
    assert out["mtp/ppl_by_loop/k2"] == pytest.approx(math.exp(2.0))
    assert out["mtp/loss_by_loop/k4"] == pytest.approx(1.5)
    assert out["mtp/ppl_by_loop/k4"] == pytest.approx(math.exp(1.5))

    metric.reset()
    assert metric.compute() == {}


def test_loop_health_rejects_non_positive_max_exponent() -> None:
    """LoopHealth validates max_exponent > 0."""
    with pytest.raises(ValueError, match="max_exponent"):
        LoopHealth(max_exponent=0.0)
