"""Unit tests for InputInjection recurrent anchor-mixing layer."""

import pytest
import torch

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS
from helion.nn.layers.looping.input_injection import InputInjection


def test_input_injection_registry_and_port_contracts() -> None:
    """InputInjection is registered in LAYERS under 'input_injection' and declares ports."""
    assert "input_injection" in LAYERS
    assert LAYERS.get("input_injection") is InputInjection
    layer = LAYERS.build({"type": "input_injection", "model_dim": 8})
    assert isinstance(layer, InputInjection)
    assert layer.input_ports == (
        PortSpec("state", ("B", "T", "D"), "floating"),
        PortSpec("input_state", ("B", "T", "D"), "floating"),
    )
    assert layer.output_ports == (PortSpec("output", ("B", "T", "D"), "floating"),)


def test_add_mode_is_default_parameter_free_and_exact() -> None:
    """Default mode='add' allocates no parameters and returns state + input_state identically."""
    torch.manual_seed(711)
    layer = InputInjection(model_dim=6)
    assert layer.mode == "add"
    assert layer.projection is None
    assert list(layer.parameters()) == []

    state = torch.randn(2, 4, 6, requires_grad=True)
    anchor = torch.randn(2, 4, 6, requires_grad=True)
    out = layer(state, anchor)
    assert torch.equal(out, state + anchor)
    out.sum().backward()
    assert state.grad is not None and torch.equal(state.grad, torch.ones_like(state))
    assert anchor.grad is not None and torch.equal(anchor.grad, torch.ones_like(anchor))


def test_linear_mode_projects_concatenated_states_and_matches_hand_calc() -> None:
    """mode='linear' applies Linear(2D, D) to [state, input_state] and matches hand math."""
    layer = InputInjection(model_dim=2, mode="linear", use_bias=True)
    assert layer.projection is not None
    assert layer.projection.weight.shape == (2, 4)
    with torch.no_grad():
        layer.projection.weight.copy_(
            torch.tensor([[1.0, 0.0, 2.0, -1.0], [0.5, -1.0, 0.0, 1.5]])
        )
        assert layer.projection.bias is not None
        layer.projection.bias.copy_(torch.tensor([0.25, -0.5]))

    state = torch.tensor([[[2.0, 3.0]]], requires_grad=True)
    anchor = torch.tensor([[[1.0, 4.0]]], requires_grad=True)
    out = layer(state, anchor)
    # Row 0: 1*2 + 0*3 + 2*1 - 1*4 + 0.25 = 0.25; Row 1: 0.5*2 - 1*3 + 0*1 + 1.5*4 - 0.5 = 3.5.
    expected = torch.tensor([[[0.25, 3.5]]])
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)

    out.sum().backward()
    assert state.grad is not None and anchor.grad is not None
    assert layer.projection.weight.grad is not None


def test_gated_mode_interpolates_with_sigmoid_gate_and_matches_hand_calc() -> None:
    """mode='gated' computes g * state + (1 - g) * input_state with g = sigmoid(proj) in (0, 1)."""
    layer = InputInjection(model_dim=2, mode="gated", use_bias=True)
    assert layer.projection is not None
    with torch.no_grad():
        layer.projection.weight.zero_()
        assert layer.projection.bias is not None
        # Logit 0.0 -> gate = 0.5; logit ln(3) -> gate = 0.75.
        layer.projection.bias.copy_(torch.tensor([0.0, float(torch.log(torch.tensor(3.0)))]))

    state = torch.tensor([[[10.0, 20.0]]], requires_grad=True)
    anchor = torch.tensor([[[2.0, 4.0]]], requires_grad=True)
    out = layer(state, anchor)
    # Dim 0: 0.5 * 10 + 0.5 * 2 = 6.0; Dim 1: 0.75 * 20 + 0.25 * 4 = 16.0.
    expected = torch.tensor([[[6.0, 16.0]]])
    # fp32 sigmoid(ln(3)) agrees with 0.75 within 1e-6.
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)
    assert ((out > anchor) & (out < state)).all()

    (out * torch.tensor([[[1.0, -2.0]]])).sum().backward()
    assert state.grad is not None and torch.isfinite(state.grad).all()
    assert anchor.grad is not None and torch.isfinite(anchor.grad).all()
    assert layer.projection.bias is not None and layer.projection.bias.grad is not None


@pytest.mark.parametrize(
    ("model_dim", "mode"),
    [(0, "add"), (-4, "linear"), (8, "concat"), (8, "mul"), (8, "")],
)
def test_invalid_mode_or_model_dim_raises_value_error(model_dim: int, mode: str) -> None:
    """Invalid injection mode or model_dim < 1 raises ValueError."""
    with pytest.raises(ValueError):
        InputInjection(model_dim=model_dim, mode=mode)
