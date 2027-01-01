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


def test_loop_conditioned_sublayer_compiled_modulation_matches_eager_grads() -> None:
    """Shared compiled functional modulation matches eager forward and gradients across layers."""
    torch.manual_seed(7)
    eager_a = LoopConditionedSublayer(model_dim=16, d_cond=8, rank=4)
    eager_b = LoopConditionedSublayer(model_dim=16, d_cond=8, rank=4)
    with torch.no_grad():
        for mod in (eager_a, eager_b):
            for p in mod.parameters():
                p.normal_(std=0.1)
    comp_a = LoopConditionedSublayer(model_dim=16, d_cond=8, rank=4)
    comp_b = LoopConditionedSublayer(model_dim=16, d_cond=8, rank=4)
    comp_a.load_state_dict(eager_a.state_dict())
    comp_b.load_state_dict(eager_b.state_dict())
    comp_a.compile_modulation()
    comp_b.compile_modulation()

    norm = RMSNorm(16)
    fn = nn.Linear(16, 16, bias=False)
    x0 = torch.randn(2, 4, 16)
    c0 = torch.randn(1, 1, 8)
    x_e, c_e = x0.clone().requires_grad_(True), c0.clone().requires_grad_(True)
    x_c, c_c = x0.clone().requires_grad_(True), c0.clone().requires_grad_(True)

    out_e = eager_b(eager_a(x_e, c_e, norm, fn), c_e, norm, fn)
    out_c = comp_b(comp_a(x_c, c_c, norm, fn), c_c, norm, fn)
    torch.testing.assert_close(out_c, out_e, atol=1e-5, rtol=1e-5)

    out_e.pow(2).mean().backward()
    out_c.pow(2).mean().backward()
    assert x_c.grad is not None and x_e.grad is not None
    assert c_c.grad is not None and c_e.grad is not None
    torch.testing.assert_close(x_c.grad, x_e.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(c_c.grad, c_e.grad, atol=1e-5, rtol=1e-5)
    for (name, p_e), (_, p_c) in zip(
        list(eager_a.named_parameters()) + list(eager_b.named_parameters()),
        list(comp_a.named_parameters()) + list(comp_b.named_parameters()),
        strict=True,
    ):
        assert p_c.grad is not None and p_e.grad is not None, name
        torch.testing.assert_close(p_c.grad, p_e.grad, atol=1e-5, rtol=1e-5, msg=name)
