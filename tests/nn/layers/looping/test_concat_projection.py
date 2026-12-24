"""Unit tests for ConcatProjection (Huginn-style) recurrent input-injection layer."""

import pytest
import torch

from helion.core.ports.port_spec import PortSpec
from helion.core.ports.port_validator import PortValidator
from helion.core.registry import LAYERS
from helion.nn.layers.looping.concat_projection import ConcatProjection


@pytest.mark.parametrize(("model_dim", "bias"), [(4, False), (4, True), (12, False), (12, True)])
def test_concat_projection_registry_ports_and_param_counts(model_dim: int, bias: bool) -> None:
    """Requirement: §9.3 — 'concat_projection' in LAYERS, (state, input)->tokens, 2D*D (+D)."""
    assert "concat_projection" in LAYERS
    assert LAYERS.get("concat_projection") is ConcatProjection
    layer = LAYERS.build({"type": "concat_projection", "model_dim": model_dim, "bias": bias})
    assert isinstance(layer, ConcatProjection)
    assert layer.input_ports == (
        PortSpec("state", ("B", "T", "D"), "floating"),
        PortSpec("input", ("B", "T", "D"), "floating"),
    )
    assert layer.output_ports == (PortSpec("tokens", ("B", "T", "D"), "floating"),)
    expected_params = 2 * model_dim * model_dim + (model_dim if bias else 0)
    actual_params = sum(p.numel() for p in layer.parameters())
    assert actual_params == expected_params


def test_concat_projection_matches_hand_computed_linear_on_cat() -> None:
    """Requirement: §9.3 — u = W_p [state, input] (+ b) matches hand math and propagates grads."""
    layer = ConcatProjection(model_dim=2, bias=True)
    with torch.no_grad():
        layer.projection.weight.copy_(
            torch.tensor([[1.0, -0.5, 2.0, 0.5], [-1.0, 1.5, 0.0, -2.0]])
        )
        assert layer.projection.bias is not None
        layer.projection.bias.copy_(torch.tensor([0.25, -0.75]))

    state = torch.tensor([[[2.0, 4.0]]], requires_grad=True)
    anchor = torch.tensor([[[1.0, -2.0]]], requires_grad=True)
    out = layer(state, input=anchor)
    # Row 0: 1*2 - 0.5*4 + 2*1 + 0.5*(-2) + 0.25 = 1.25; Row 1: -2 + 6 + 0 + 4 - 0.75 = 7.25.
    expected = torch.tensor([[[1.25, 7.25]]])
    # fp32 small integer/quarter arithmetic is exact within 1e-6.
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)

    out.sum().backward()
    assert state.grad is not None and torch.isfinite(state.grad).all()
    assert anchor.grad is not None and torch.isfinite(anchor.grad).all()
    assert layer.projection.weight.grad is not None

    torch.manual_seed(811)
    proj_no_bias = ConcatProjection(model_dim=5, bias=False)
    s_batch = torch.randn(2, 3, 5)
    x_batch = torch.randn(2, 3, 5)
    manual = torch.cat([s_batch, x_batch], dim=-1) @ proj_no_bias.projection.weight.T
    torch.testing.assert_close(proj_no_bias(s_batch, input=x_batch), manual, atol=1e-6, rtol=1e-6)


def test_concat_projection_fixed_seed_determinism_and_port_hooks() -> None:
    """Requirement: §9.3/§9.6 — fixed seed reproduces exact outputs and satisfies port hooks."""
    torch.manual_seed(812)
    layer_a = ConcatProjection(model_dim=6, bias=True)
    torch.manual_seed(812)
    layer_b = ConcatProjection(model_dim=6, bias=True)
    PortValidator.attach_hooks(layer_a, layer_a.input_ports, layer_a.output_ports, "inject")

    torch.manual_seed(813)
    state = torch.randn(2, 4, 6)
    anchor = torch.randn(2, 4, 6)
    out_a = layer_a(state=state, input=anchor)
    out_b = layer_b(state=state, input=anchor)
    assert out_a.shape == (2, 4, 6)
    assert torch.equal(out_a, out_b)


@pytest.mark.parametrize("bad_dim", [0, -1, -8])
def test_concat_projection_invalid_model_dim_raises_value_error(bad_dim: int) -> None:
    """Requirement: §9.3 — model_dim < 1 raises ValueError at construction."""
    with pytest.raises(ValueError, match="model_dim"):
        ConcatProjection(model_dim=bad_dim)
