"""Unit tests for Helion's SwiGLU feed-forward layer."""

import pytest
import torch

from helion.core.registry import LAYERS
from helion.nn.layers.feedforward.swiglu import SwiGLU


def test_swiglu_registered_in_layers_registry() -> None:
    """Spec §5 (M3 SwiGLU): SwiGLU is registered in LAYERS under 'swiglu'."""
    assert "swiglu" in LAYERS
    assert LAYERS.get("swiglu") is SwiGLU


@pytest.mark.parametrize("use_bias", [False, True])
def test_shapes_parameter_counts_and_zero_fixed_point(use_bias: bool) -> None:
    """Spec §5 (M3 SwiGLU): down(silu(gate(x)) * up(x)) matches shapes and param counts."""
    torch.manual_seed(421)
    model_dim, hidden_dim = 16, 32
    ffn = SwiGLU(model_dim=model_dim, hidden_dim=hidden_dim, use_bias=use_bias)

    expected_params = 3 * model_dim * hidden_dim
    if use_bias:
        expected_params += 2 * hidden_dim + model_dim
    assert sum(p.numel() for p in ffn.parameters()) == expected_params

    out = ffn(torch.randn(2, 6, model_dim))
    assert out.shape == (2, 6, model_dim)

    if not use_bias:
        zeros_out = ffn(torch.zeros(1, 3, model_dim))
        assert torch.count_nonzero(zeros_out).item() == 0


def test_gradient_flow_determinism_and_state_dict_round_trip() -> None:
    """Spec §5 (M3 SwiGLU): gradients reach all projections and state_dict round-trips."""
    torch.manual_seed(422)
    ffn = SwiGLU(model_dim=12, hidden_dim=24, use_bias=True)
    tokens = torch.randn(2, 5, 12, requires_grad=True)

    out_1 = ffn(tokens)
    out_2 = ffn(tokens.detach())
    assert torch.equal(out_1.detach(), out_2)

    out_1.pow(2).mean().backward()
    assert tokens.grad is not None and torch.isfinite(tokens.grad).all()
    for name, param in ffn.named_parameters():
        assert param.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(param.grad).all()

    cloned = SwiGLU(model_dim=12, hidden_dim=24, use_bias=True)
    cloned.load_state_dict(ffn.state_dict())
    torch.testing.assert_close(cloned(tokens.detach()), out_2, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(("model_dim", "hidden_dim"), [(0, 16), (-8, 16), (8, 0), (8, -16)])
def test_invalid_dimensions_raise_value_error(model_dim: int, hidden_dim: int) -> None:
    """Spec §5 (M3 SwiGLU): non-positive model_dim or hidden_dim raises ValueError."""
    with pytest.raises(ValueError):
        SwiGLU(model_dim=model_dim, hidden_dim=hidden_dim)


def test_swiglu_dropout_validates_and_is_noop_in_eval() -> None:
    """SwiGLU dropout validates [0, 1) and matches dropout=0.0 in eval mode."""
    with pytest.raises(ValueError):
        SwiGLU(model_dim=8, hidden_dim=16, dropout=1.0)
    with pytest.raises(ValueError):
        SwiGLU(model_dim=8, hidden_dim=16, dropout=-0.1)
    torch.manual_seed(7)
    base = SwiGLU(model_dim=8, hidden_dim=16, dropout=0.0)
    drop = SwiGLU(model_dim=8, hidden_dim=16, dropout=0.5)
    drop.load_state_dict(base.state_dict())
    base.eval()
    drop.eval()
    x = torch.randn(2, 4, 8)
    torch.testing.assert_close(drop(x), base(x))


@pytest.mark.parametrize(
    ("dtype", "atol", "rtol"),
    [
        (torch.float32, 1e-5, 1e-5),
        (torch.bfloat16, 1e-2, 1e-2),
    ],
)
def test_swiglu_fused_vs_unfused_forward_backward_and_param_parity(
    dtype: torch.dtype,
    atol: float,
    rtol: float,
) -> None:
    """Fused gate_up SwiGLU matches unfused forward, backward, and exact parameter count."""
    torch.manual_seed(423)
    model_dim, hidden_dim = 16, 32
    unfused = SwiGLU(
        model_dim=model_dim, hidden_dim=hidden_dim, use_bias=True, use_fused_projections=False
    ).to(dtype=dtype)
    fused = SwiGLU(
        model_dim=model_dim, hidden_dim=hidden_dim, use_bias=True, use_fused_projections=True
    ).to(dtype=dtype)

    assert hasattr(fused, "gate_up")
    assert not hasattr(fused, "gate")
    assert not hasattr(fused, "up")
    assert sum(p.numel() for p in fused.parameters()) == sum(
        p.numel() for p in unfused.parameters()
    )

    with torch.no_grad():
        fused.gate_up.weight.copy_(torch.cat([unfused.gate.weight, unfused.up.weight], dim=0))
        assert fused.gate_up.bias is not None
        assert unfused.gate.bias is not None and unfused.up.bias is not None
        fused.gate_up.bias.copy_(torch.cat([unfused.gate.bias, unfused.up.bias], dim=0))
        fused.down.weight.copy_(unfused.down.weight)
        assert fused.down.bias is not None and unfused.down.bias is not None
        fused.down.bias.copy_(unfused.down.bias)

    base_x = torch.randn(2, 6, model_dim, dtype=dtype)
    x_unfused = base_x.clone().requires_grad_(True)
    x_fused = base_x.clone().requires_grad_(True)

    out_unfused = unfused(x_unfused)
    out_fused = fused(x_fused)
    torch.testing.assert_close(out_fused, out_unfused, atol=atol, rtol=rtol)

    grad_out = torch.randn_like(out_unfused)
    out_unfused.backward(grad_out)
    out_fused.backward(grad_out)

    assert x_fused.grad is not None and x_unfused.grad is not None
    torch.testing.assert_close(x_fused.grad, x_unfused.grad, atol=atol, rtol=rtol)
    assert fused.gate_up.weight.grad is not None
    assert unfused.gate.weight.grad is not None and unfused.up.weight.grad is not None
    expected_gu_grad = torch.cat([unfused.gate.weight.grad, unfused.up.weight.grad], dim=0)
    torch.testing.assert_close(fused.gate_up.weight.grad, expected_gu_grad, atol=atol, rtol=rtol)
    assert fused.down.weight.grad is not None and unfused.down.weight.grad is not None
    torch.testing.assert_close(
        fused.down.weight.grad, unfused.down.weight.grad, atol=atol, rtol=rtol
    )
