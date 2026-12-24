"""Unit tests for GatedInterpolation recurrent input-injection layer."""

import math

import pytest
import torch

from helion.core.ports.port_spec import PortSpec
from helion.core.ports.port_validator import PortValidator
from helion.core.registry import LAYERS
from helion.nn.layers.looping.gated_interpolation import GatedInterpolation


@pytest.mark.parametrize(("model_dim", "bias"), [(4, False), (4, True), (10, False), (10, True)])
def test_gated_interpolation_registry_ports_and_param_counts(model_dim: int, bias: bool) -> None:
    """Requirement: §9.3 — 'gated_interpolation' in LAYERS, (state, input)->tokens, 2D*D (+D)."""
    assert "gated_interpolation" in LAYERS
    assert LAYERS.get("gated_interpolation") is GatedInterpolation
    layer = LAYERS.build({"type": "gated_interpolation", "model_dim": model_dim, "bias": bias})
    assert isinstance(layer, GatedInterpolation)
    assert layer.input_ports == (
        PortSpec("state", ("B", "T", "D"), "floating"),
        PortSpec("input", ("B", "T", "D"), "floating"),
    )
    assert layer.output_ports == (PortSpec("tokens", ("B", "T", "D"), "floating"),)
    expected_params = 2 * model_dim * model_dim + (model_dim if bias else 0)
    assert sum(p.numel() for p in layer.parameters()) == expected_params


def test_gated_interpolation_gate_in_unit_interval_and_hand_worked_values() -> None:
    """Requirement: §9.3 — element-wise gate in [0, 1] and convex combination matches hand math."""
    torch.manual_seed(831)
    layer = GatedInterpolation(model_dim=6, bias=True)
    PortValidator.attach_hooks(layer, layer.input_ports, layer.output_ports, "inject")
    state = torch.randn(2, 4, 6) * 25.0
    anchor = torch.randn(2, 4, 6) * 25.0
    gate = torch.sigmoid(layer.gate_proj(torch.cat([state, anchor], dim=-1)))
    assert ((gate >= 0.0) & (gate <= 1.0)).all()

    out = layer(state=state, input=anchor)
    low, high = torch.minimum(state, anchor) - 1e-5, torch.maximum(state, anchor) + 1e-5
    assert ((out >= low) & (out <= high)).all()

    hand = GatedInterpolation(model_dim=2, bias=True)
    with torch.no_grad():
        hand.gate_proj.weight.zero_()
        assert hand.gate_proj.bias is not None
        # Logits [0, ln(3)] -> gates [0.5, 0.75].
        hand.gate_proj.bias.copy_(torch.tensor([0.0, math.log(3.0)]))
    h_out = hand(torch.tensor([[[10.0, 20.0]]]), input=torch.tensor([[[2.0, 4.0]]]))
    # Dim 0: 0.5*10 + 0.5*2 = 6.0; Dim 1: 0.75*20 + 0.25*4 = 16.0 (fp32 ~1e-6).
    torch.testing.assert_close(h_out, torch.tensor([[[6.0, 16.0]]]), atol=1e-6, rtol=1e-6)


def test_gated_interpolation_extreme_bias_approaches_state_or_input_and_determinism() -> None:
    """Requirement: §9.3 — approaches state for gate bias >> 0, input for << 0, and is seeded."""
    torch.manual_seed(832)
    state = torch.randn(2, 3, 4, requires_grad=True)
    anchor = torch.randn(2, 3, 4, requires_grad=True)

    layer = GatedInterpolation(model_dim=4, bias=True)
    with torch.no_grad():
        layer.gate_proj.weight.zero_()
        assert layer.gate_proj.bias is not None
        # sigmoid(20.0) = 1 - 2.06e-9 -> output equals state within 1e-6.
        layer.gate_proj.bias.fill_(20.0)
    out_hi = layer(state=state, input=anchor)
    torch.testing.assert_close(out_hi, state, atol=1e-6, rtol=1e-6)

    with torch.no_grad():
        assert layer.gate_proj.bias is not None
        # sigmoid(-20.0) = 2.06e-9 -> output equals input within 1e-6.
        layer.gate_proj.bias.fill_(-20.0)
    out_lo = layer(state=state, input=anchor)
    torch.testing.assert_close(out_lo, anchor, atol=1e-6, rtol=1e-6)

    torch.manual_seed(833)
    first = GatedInterpolation(model_dim=4, bias=True)
    torch.manual_seed(833)
    second = GatedInterpolation(model_dim=4, bias=True)
    res_1 = first(state=state, input=anchor)
    assert torch.equal(res_1, second(state=state.detach(), input=anchor.detach()))
    res_1.sum().backward()
    assert state.grad is not None and anchor.grad is not None
    assert first.gate_proj.weight.grad is not None


@pytest.mark.parametrize("bad_dim", [0, -1, -5])
def test_gated_interpolation_invalid_model_dim_raises_value_error(bad_dim: int) -> None:
    """Requirement: §9.3 — model_dim < 1 raises ValueError at construction."""
    with pytest.raises(ValueError, match="model_dim"):
        GatedInterpolation(model_dim=bad_dim)
