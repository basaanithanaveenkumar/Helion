"""Unit tests for AdaptiveDeltaUpdate."""

import pytest
import torch

from helion.core.registry import LAYERS
from helion.nn.layers.looping.adaptive_delta_update import AdaptiveDeltaUpdate


def test_adaptive_delta_update_registered() -> None:
    """AdaptiveDeltaUpdate is registered in LAYERS under 'adaptive_delta_update'."""
    assert "adaptive_delta_update" in LAYERS
    assert LAYERS.get("adaptive_delta_update") is AdaptiveDeltaUpdate


def test_adaptive_delta_update_shape_and_gradients() -> None:
    """Output preserves shape and gradients flow to inputs and all gate parameters."""
    torch.manual_seed(0)
    gate = AdaptiveDeltaUpdate(model_dim=16, d_cond=8)
    s_prev = torch.randn(2, 4, 16, requires_grad=True)
    s_tilde = torch.randn(2, 4, 16, requires_grad=True)
    candidate = torch.randn(2, 4, 16, requires_grad=True)
    cond = torch.randn(1, 1, 8, requires_grad=True)

    out = gate(s_prev, s_tilde, candidate, cond)
    assert out.shape == s_prev.shape

    out.sum().backward()
    assert s_prev.grad is not None and s_prev.grad.abs().sum() > 0
    assert candidate.grad is not None and candidate.grad.abs().sum() > 0
    assert gate.w_beta.weight.grad is not None and gate.w_beta.weight.grad.abs().sum() > 0
    assert gate.gamma.grad is not None and gate.gamma.grad.abs().sum() > 0
    assert (
        gate.exit_gate_proj.weight.grad is not None
        and gate.exit_gate_proj.weight.grad.abs().sum() > 0
    )


def test_adaptive_delta_update_invalid_args_raise() -> None:
    """Invalid dims or mismatched tensor shapes raise ValueError."""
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
