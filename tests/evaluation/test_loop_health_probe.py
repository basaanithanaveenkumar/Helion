"""Unit tests for LoopHealthProbe."""

import pytest
import torch
import torch.nn as nn

from helion.evaluation.loop_health_probe import LoopHealthProbe


class _DummyLoopedModule(nn.Module):
    """Minimal module with head and adapter parameters matching LoopHealthProbe tokens."""

    def __init__(self) -> None:
        super().__init__()
        self.attn_cond = nn.Module()
        self.attn_cond.scale = nn.Linear(4, 4, bias=False)
        self.attn_cond.gate = nn.Linear(4, 2, bias=False)
        self.attn_cond.down = nn.Linear(4, 2, bias=False)
        self.attn_cond.up = nn.Linear(2, 4, bias=False)
        self.unrelated = nn.Linear(4, 4, bias=False)


def test_loop_health_probe_invalid_threshold_raises() -> None:
    """Non-positive max_act_rms raises ValueError."""
    with pytest.raises(ValueError, match="max_act_rms"):
        LoopHealthProbe(max_act_rms=0.0)


def test_loop_health_probe_detects_dead_grads_and_computes_norms() -> None:
    """Probe counts None and all-zero grads as dead and computes head/adapter L2 norms."""
    model = _DummyLoopedModule()
    # scale: non-zero grad (norm = 3.0)
    model.attn_cond.scale.weight.grad = torch.zeros_like(model.attn_cond.scale.weight)
    model.attn_cond.scale.weight.grad[0, 0] = 3.0
    # gate: all-zero grad (dead)
    model.attn_cond.gate.weight.grad = torch.zeros_like(model.attn_cond.gate.weight)
    # down: non-zero grad (norm = 4.0)
    model.attn_cond.down.weight.grad = torch.zeros_like(model.attn_cond.down.weight)
    model.attn_cond.down.weight.grad[0, 0] = 4.0
    # up: None grad (dead)
    model.attn_cond.up.weight.grad = None
    # unrelated: None grad (ignored by probe)
    model.unrelated.weight.grad = None

    probe = LoopHealthProbe(max_act_rms=10.0)
    metrics = probe.inspect(model, diagnostics=None)

    assert metrics["loop/dead_grad_count"] == 2.0
    assert metrics["loop/head_grad_norm"] == pytest.approx(3.0)
    assert metrics["loop/adapter_grad_norm"] == pytest.approx(4.0)
    assert metrics["loop/act_rms_max"] == 0.0
    assert metrics["loop/state_delta_norm_max"] == 0.0
    assert metrics["loop/is_blowing_up"] == 0.0


def test_loop_health_probe_detects_blow_up_on_threshold_and_nan() -> None:
    """Probe sets loop/is_blowing_up to 1.0 when act_rms_max exceeds threshold or is NaN."""
    model = _DummyLoopedModule()
    probe = LoopHealthProbe(max_act_rms=5.0)

    ok_metrics = probe.inspect(
        model,
        diagnostics={
            "loop_act_rms": [torch.tensor(1.5), torch.tensor(4.5)],
            "loop_state_delta_norm": [torch.tensor(0.2), torch.tensor(0.8)],
        },
    )
    assert ok_metrics["loop/act_rms_max"] == pytest.approx(4.5)
    assert ok_metrics["loop/state_delta_norm_max"] == pytest.approx(0.8)
    assert ok_metrics["loop/is_blowing_up"] == 0.0

    high_metrics = probe.inspect(
        model,
        diagnostics={"loop_act_rms": [torch.tensor(2.0), torch.tensor(5.5)]},
    )
    assert high_metrics["loop/act_rms_max"] == pytest.approx(5.5)
    assert high_metrics["loop/is_blowing_up"] == 1.0

    nan_metrics = probe.inspect(
        model,
        diagnostics={"loop_act_rms": [torch.tensor(1.0), torch.tensor(float("nan"))]},
    )
    assert nan_metrics["loop/is_blowing_up"] == 1.0
