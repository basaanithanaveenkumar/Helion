"""Unit tests for Helion's float32-upcast RMSNorm layer."""

import pytest
import torch

from helion.core.registry import LAYERS
from helion.nn.layers.normalization.rms_norm import RMSNorm


def test_rms_norm_registered_in_layers_registry() -> None:
    """Spec §5 (M3 RMSNorm): RMSNorm is registered in LAYERS under 'rms_norm'."""
    assert "rms_norm" in LAYERS
    assert LAYERS.get("rms_norm") is RMSNorm


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_forward_formula_float32_upcast_and_dtype_preservation(dtype: torch.dtype) -> None:
    """Spec §5 (M3 RMSNorm): computes RMS in float32 and casts output back to input dtype."""
    torch.manual_seed(401)
    norm = RMSNorm(dim=16, eps=1e-6).to(dtype)
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.5, 2.0, 16, dtype=dtype))

    tokens = torch.randn(2, 5, 16, dtype=dtype)
    out = norm(tokens)
    assert out.shape == (2, 5, 16)
    assert out.dtype == dtype

    tokens_f32 = tokens.float()
    rms = torch.sqrt(tokens_f32.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    expected = ((tokens_f32 / rms) * norm.weight.float()).to(dtype)

    tol = 1e-6 if dtype == torch.float32 else 2e-2
    # fp32 matches to 1e-6; bf16 rounding has 7-bit mantissa (~1e-2).
    torch.testing.assert_close(out, expected, atol=tol, rtol=tol)


def test_positive_rescaling_invariance_and_arbitrary_leading_dims() -> None:
    """Spec §5 (M3 RMSNorm): positive scalar rescaling leaves normalized vectors invariant."""
    torch.manual_seed(402)
    norm = RMSNorm(dim=12, eps=1e-8)
    x_4d = torch.randn(2, 3, 4, 12) + 0.5

    out_base = norm(x_4d)
    out_scaled = norm(x_4d * 25.0)
    assert out_base.shape == (2, 3, 4, 12)
    # Positive rescaling cancels in x / sqrt(mean(x^2) + eps) up to ~1e-5 fp32 precision.
    torch.testing.assert_close(out_scaled, out_base, atol=1e-5, rtol=1e-5)


def test_gradient_flow_determinism_and_state_dict() -> None:
    """Spec §5 (M3 RMSNorm): gradients flow to input and weight; state_dict round-trips."""
    torch.manual_seed(403)
    norm = RMSNorm(dim=8)
    tokens = torch.randn(2, 4, 8, requires_grad=True)

    out_1 = norm(tokens)
    out_2 = norm(tokens.detach())
    assert torch.equal(out_1.detach(), out_2)

    out_1.pow(2).sum().backward()
    assert tokens.grad is not None and torch.isfinite(tokens.grad).all()
    assert norm.weight.grad is not None and torch.isfinite(norm.weight.grad).all()

    restored = RMSNorm(dim=8)
    restored.load_state_dict(norm.state_dict())
    torch.testing.assert_close(restored(tokens.detach()), out_2, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(("dim", "eps"), [(0, 1e-6), (-8, 1e-6), (8, 0.0), (8, -1e-5)])
def test_invalid_init_args_raise_value_error(dim: int, eps: float) -> None:
    """Spec §5 (M3 RMSNorm): non-positive dim or eps raises ValueError."""
    with pytest.raises(ValueError):
        RMSNorm(dim=dim, eps=eps)


def test_bf16_input_with_fp32_weight_preserves_bf16_dtype_and_matches_fp32_reference() -> None:
    """Spec 2.11: bf16 input with fp32 weight returns bf16 (not fp32) matching fp32-scaled ref."""
    torch.manual_seed(404)
    norm = RMSNorm(dim=16, eps=1e-6)
    assert norm.weight.dtype == torch.float32
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.5, 2.0, 16, dtype=torch.float32))

    tokens = torch.randn(2, 5, 16, dtype=torch.bfloat16, requires_grad=True)
    out = norm(tokens)
    assert out.shape == (2, 5, 16)
    assert out.dtype == torch.bfloat16

    x_fp32 = tokens.detach().float()
    inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    expected = ((x_fp32 * inv_rms) * norm.weight.detach().float()).to(torch.bfloat16)
    torch.testing.assert_close(out.detach(), expected, atol=0.0, rtol=0.0)

    out.float().pow(2).sum().backward()
    assert tokens.grad is not None and tokens.grad.dtype == torch.bfloat16
    assert torch.isfinite(tokens.grad).all()
    assert norm.weight.grad is not None and norm.weight.grad.dtype == torch.float32
    assert torch.isfinite(norm.weight.grad).all()
