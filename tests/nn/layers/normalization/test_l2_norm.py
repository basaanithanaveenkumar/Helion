"""Unit tests for L2Norm recurrent hidden-state normalization layer."""

import pytest
import torch

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS
from helion.nn.layers.normalization.l2_norm import L2Norm


def test_l2_norm_registry_ports_and_parameter_free() -> None:
    """L2Norm is registered in LAYERS under 'l2_norm', declares ports, and has no weights."""
    assert "l2_norm" in LAYERS
    assert LAYERS.get("l2_norm") is L2Norm
    layer = LAYERS.build({"type": "l2_norm"})
    assert isinstance(layer, L2Norm)
    assert list(layer.parameters()) == []
    assert layer.input_ports == (PortSpec("tokens", ("...", "D"), "floating"),)
    assert layer.output_ports == (PortSpec("output", ("...", "D"), "floating"),)


def test_hand_worked_3_4_to_unit_norm_and_leading_dims() -> None:
    """Hand-worked [3.0, 4.0] normalizes to [0.6, 0.8] and arbitrary leading dims have norm 1."""
    layer = L2Norm(eps=1e-6)
    vec = torch.tensor([[3.0, 4.0], [-3.0, 4.0]], dtype=torch.float32)
    out = layer(vec)
    expected = torch.tensor([[0.6, 0.8], [-0.6, 0.8]], dtype=torch.float32)
    # fp32 division by 5.0 is exact to IEEE-754 single precision (~1e-7).
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)

    torch.manual_seed(701)
    batch_4d = torch.randn(2, 3, 4, 8, dtype=torch.float32) * 5.0 + 1.0
    normed_4d = layer(batch_4d)
    assert normed_4d.shape == (2, 3, 4, 8)
    norms = normed_4d.norm(p=2.0, dim=-1)
    torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dtype_preservation_and_fp32_upcast_stability(dtype: torch.dtype) -> None:
    """L2Norm computes norms in fp32 upcast and returns the caller's original dtype."""
    layer = L2Norm(eps=1e-6)
    # Large magnitude values (300, 400 -> 300^2 + 400^2 = 250000) require fp32 accumulation.
    tokens = torch.tensor([[[300.0, 400.0], [0.0, -50.0]]], dtype=dtype)
    out = layer(tokens)
    assert out.dtype == dtype
    expected = torch.tensor([[[0.6, 0.8], [0.0, -1.0]]], dtype=dtype)
    # fp32 matches to 1e-6; bf16 has a 7-bit mantissa (~1e-2 rounding step).
    tol = 1e-6 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out, expected, atol=tol, rtol=tol)


def test_zero_vector_stays_finite_and_gradients_flow() -> None:
    """Zero vectors clamp by eps without NaN/Inf, and non-zero inputs propagate gradients."""
    layer = L2Norm(eps=1e-6)
    zeros = torch.zeros(2, 3, 4, dtype=torch.float32)
    zero_out = layer(zeros)
    assert torch.isfinite(zero_out).all()
    torch.testing.assert_close(zero_out, zeros, atol=1e-7, rtol=1e-7)

    tokens = torch.tensor([[3.0, 4.0]], dtype=torch.float32, requires_grad=True)
    # Target direction [1.0, 0.0] yields non-zero gradient orthogonal to [0.6, 0.8].
    loss = (layer(tokens) * torch.tensor([[1.0, 0.0]])).sum()
    loss.backward()
    assert tokens.grad is not None and torch.isfinite(tokens.grad).all()
    # d(x_0 / ||x||)/dx = [16/125, -12/125] = [0.128, -0.096].
    expected_grad = torch.tensor([[0.128, -0.096]], dtype=torch.float32)
    torch.testing.assert_close(tokens.grad, expected_grad, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("scale", [0.5, 2.5, 4.0])
def test_non_unit_scale_sets_output_l2_norm(scale: float) -> None:
    """Requirement: §9.3 — L2Norm(scale != 1.0) scales each output vector to L2 norm == scale."""
    layer = LAYERS.build({"type": "l2_norm", "eps": 1e-6, "scale": scale})
    assert isinstance(layer, L2Norm) and layer.scale == scale

    hand = layer(torch.tensor([[3.0, 4.0]], dtype=torch.float32))
    torch.testing.assert_close(
        hand, torch.tensor([[0.6 * scale, 0.8 * scale]], dtype=torch.float32), atol=1e-6, rtol=1e-6
    )

    torch.manual_seed(702)
    batch = torch.randn(2, 4, 8, dtype=torch.float32) * 3.0 - 0.5
    out = layer(batch)
    norms = out.norm(p=2.0, dim=-1)
    torch.testing.assert_close(norms, torch.full_like(norms, scale), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("bad_eps", [0.0, -1e-6, -2.5])
def test_non_positive_eps_raises_value_error(bad_eps: float) -> None:
    """Non-positive eps raises ValueError at construction."""
    with pytest.raises(ValueError, match="eps"):
        L2Norm(eps=bad_eps)


@pytest.mark.parametrize("bad_scale", [0.0, -1e-6, -3.0])
def test_non_positive_scale_raises_value_error(bad_scale: float) -> None:
    """Requirement: §9.3 — non-positive scale (<= 0) raises ValueError at construction."""
    with pytest.raises(ValueError, match="scale"):
        L2Norm(scale=bad_scale)
