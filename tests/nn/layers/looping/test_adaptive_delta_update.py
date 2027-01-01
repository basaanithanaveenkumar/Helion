"""Unit tests for AdaptiveDeltaUpdate."""

import pytest
import torch

from helion.core.registry import LAYERS
from helion.nn.layers.looping.adaptive_delta_update import AdaptiveDeltaUpdate


def test_adaptive_delta_update_registered() -> None:
    """AdaptiveDeltaUpdate is registered in LAYERS under 'adaptive_delta_update'."""
    assert "adaptive_delta_update" in LAYERS
    assert LAYERS.get("adaptive_delta_update") is AdaptiveDeltaUpdate


def test_adaptive_delta_update_exact_pi_exit_factor_at_zero_init() -> None:
    """At zero-init, loop 1 blends with pi=1 and loop >= 2 is an exact identity (pi=0)."""
    torch.manual_seed(0)
    gate = AdaptiveDeltaUpdate(model_dim=16, d_cond=8)
    s_prev = torch.randn(2, 4, 16)
    candidate = torch.randn(2, 4, 16)
    s_tilde = torch.randn(2, 4, 16)
    cond = torch.randn(1, 1, 8)

    out_loop1 = gate(s_prev, candidate, s_tilde, cond, loop_idx=1)
    expected_beta = 0.5 * torch.nn.functional.softplus(torch.zeros(16))
    expected_loop1 = s_prev + expected_beta * (candidate - s_prev)
    assert torch.allclose(out_loop1, expected_loop1, atol=1e-6)

    out_loop2 = gate(s_prev, candidate, s_tilde, cond, loop_idx=2)
    assert torch.allclose(out_loop2, s_prev, atol=1e-6)


def test_adaptive_delta_update_shape_and_gradients() -> None:
    """Output preserves shape and gradients flow to inputs and all gate parameters."""
    torch.manual_seed(0)
    gate = AdaptiveDeltaUpdate(model_dim=16, d_cond=8)
    s_prev = torch.randn(2, 4, 16, requires_grad=True)
    candidate = torch.randn(2, 4, 16, requires_grad=True)
    s_tilde = torch.randn(2, 4, 16, requires_grad=True)
    cond = torch.randn(1, 1, 8, requires_grad=True)

    out = gate(s_prev, candidate, s_tilde, cond, loop_idx=1)
    assert out.shape == s_prev.shape

    out.sum().backward()
    assert s_prev.grad is not None and s_prev.grad.abs().sum() > 0
    assert candidate.grad is not None and candidate.grad.abs().sum() > 0
    assert gate.w_beta.weight.grad is not None
    assert gate.w_beta.bias.grad is not None
    assert gate.gamma.grad is not None and gate.gamma.grad.abs().sum() > 0
    assert gate.exit_gate.weight.grad is not None and gate.exit_gate.weight.grad.abs().sum() > 0


def test_adaptive_delta_update_invalid_args_raise() -> None:
    """Invalid dims, mismatched shapes, or loop_idx < 1 raise ValueError."""
    with pytest.raises(ValueError, match="model_dim"):
        AdaptiveDeltaUpdate(model_dim=0, d_cond=8)
    with pytest.raises(ValueError, match="d_cond"):
        AdaptiveDeltaUpdate(model_dim=16, d_cond=0)

    gate = AdaptiveDeltaUpdate(model_dim=16, d_cond=8)
    with pytest.raises(ValueError, match="Shape mismatch"):
        gate(
            torch.randn(2, 4, 16),
            torch.randn(2, 3, 16),
            torch.randn(2, 4, 16),
            torch.randn(1, 1, 8),
        )
    with pytest.raises(ValueError, match="loop_idx"):
        gate(
            torch.randn(2, 4, 16),
            torch.randn(2, 4, 16),
            torch.randn(2, 4, 16),
            torch.randn(1, 1, 8),
            loop_idx=0,
        )


@pytest.mark.parametrize("loop_idx", [1, 2])
def test_adaptive_delta_update_autocast_preserves_bf16_residual_and_fp32_gamma_grad(
    loop_idx: int,
) -> None:
    """Under bf16 autocast with fp32 gamma, output stays bf16 and gamma.grad stays fp32."""
    torch.manual_seed(77)
    gate = AdaptiveDeltaUpdate(model_dim=16, d_cond=8)
    with torch.no_grad():
        for p in gate.parameters():
            p.normal_(mean=0.0, std=0.1)
    assert gate.gamma.dtype == torch.float32

    s_prev = torch.randn(2, 4, 16, dtype=torch.bfloat16, requires_grad=True)
    candidate = torch.randn(2, 4, 16, dtype=torch.bfloat16, requires_grad=True)
    s_tilde = torch.randn(2, 4, 16, dtype=torch.bfloat16, requires_grad=True)
    cond = torch.randn(1, 1, 8, dtype=torch.bfloat16, requires_grad=True)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = gate(s_prev, candidate, s_tilde, cond, loop_idx=loop_idx)
    assert out.dtype == torch.bfloat16

    out.float().pow(2).sum().backward()
    assert gate.gamma.grad is not None
    assert gate.gamma.grad.dtype == torch.float32
    assert torch.isfinite(gate.gamma.grad).all()
    assert gate.gamma.grad.abs().sum().item() > 0.0
    assert s_prev.grad is not None and s_prev.grad.dtype == torch.bfloat16
