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
