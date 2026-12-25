"""Unit tests for LoopConditionedSublayer."""

import pytest
import torch
import torch.nn as nn

from helion.core.registry import LAYERS
from helion.nn.layers.looping.loop_conditioned_sublayer import LoopConditionedSublayer
from helion.nn.layers.normalization.rms_norm import RMSNorm


def test_loop_conditioned_sublayer_registered() -> None:
    """LoopConditionedSublayer is registered in LAYERS under 'loop_conditioned_sublayer'."""
    assert "loop_conditioned_sublayer" in LAYERS
    assert LAYERS.get("loop_conditioned_sublayer") is LoopConditionedSublayer


def test_loop_conditioned_sublayer_zero_init_matches_bare_residual() -> None:
    """At zero-init conditioning, output equals tokens + fn(norm(tokens))."""
    torch.manual_seed(0)
    sub = LoopConditionedSublayer(model_dim=16, d_cond=8, rank=4)
    norm = RMSNorm(16)
    fn = nn.Linear(16, 16, bias=False)
    tokens = torch.randn(2, 4, 16)
    cond = torch.randn(1, 1, 8)

    out = sub(tokens, cond, norm, fn)
    expected = tokens + fn(norm(tokens))
    assert torch.allclose(out, expected, atol=1e-6)


def test_loop_conditioned_sublayer_gradients() -> None:
    """Gradients flow to tokens, cond, conditioning heads, and low-rank adapter."""
    torch.manual_seed(0)
    sub = LoopConditionedSublayer(model_dim=16, d_cond=8, rank=4)
    norm = RMSNorm(16)
    fn = nn.Linear(16, 16, bias=False)
    tokens = torch.randn(2, 4, 16, requires_grad=True)
    cond = torch.randn(1, 1, 8, requires_grad=True)

    out = sub(tokens, cond, norm, fn)
    out.sum().backward()
    assert tokens.grad is not None and tokens.grad.abs().sum() > 0
    assert sub.scale.weight.grad is not None and sub.scale.weight.grad.abs().sum() > 0
    assert sub.shift.weight.grad is not None and sub.shift.weight.grad.abs().sum() > 0
    assert sub.out.weight.grad is not None and sub.out.weight.grad.abs().sum() > 0
    assert sub.gate.weight.grad is not None and sub.gate.weight.grad.abs().sum() > 0


def test_loop_conditioned_sublayer_invalid_args_raise() -> None:
    """Invalid dimensions raise ValueError."""
    with pytest.raises(ValueError, match="model_dim"):
        LoopConditionedSublayer(model_dim=0, d_cond=8, rank=4)
    with pytest.raises(ValueError, match="d_cond"):
        LoopConditionedSublayer(model_dim=16, d_cond=0, rank=4)
    with pytest.raises(ValueError, match="rank"):
        LoopConditionedSublayer(model_dim=16, d_cond=8, rank=0)
