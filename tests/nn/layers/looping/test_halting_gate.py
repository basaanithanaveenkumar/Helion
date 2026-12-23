"""Unit tests for HaltingGate per-token dynamic halting probability layer."""

import pytest
import torch

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS
from helion.nn.layers.looping.halting_gate import HaltingGate


def test_halting_gate_registry_and_port_contracts() -> None:
    """HaltingGate is registered in LAYERS under 'halting_gate' and declares ports."""
    assert "halting_gate" in LAYERS
    assert LAYERS.get("halting_gate") is HaltingGate
    gate = LAYERS.build({"type": "halting_gate", "model_dim": 8})
    assert isinstance(gate, HaltingGate)
    assert gate.input_ports == (PortSpec("tokens", ("B", "T", "D"), "floating"),)
    assert gate.output_ports == (PortSpec("halting_prob", ("B", "T", 1), "floating"),)


def test_output_shape_strict_unit_interval_and_bias_init_value() -> None:
    """Output has shape (B, T, 1) strictly in (0, 1) and equals sigmoid(-2.0) at init."""
    torch.manual_seed(731)
    gate = HaltingGate(model_dim=8, bias_init=-2.0)
    tokens = torch.randn(2, 5, 8) * 3.0 + 1.0
    probs = gate(tokens)

    assert probs.shape == (2, 5, 1)
    assert ((probs > 0.0) & (probs < 1.0)).all()
    expected = torch.full((2, 5, 1), float(torch.sigmoid(torch.tensor(-2.0)).item()))
    # Zero-init proj.weight gives exact bias_init logit across all positions within fp32 1e-6.
    torch.testing.assert_close(probs, expected, atol=1e-6, rtol=1e-6)


def test_gradient_flow_to_proj_weight_bias_and_input_tokens() -> None:
    """Gradients flow cleanly to proj.weight, proj.bias, norm.weight, and input tokens."""
    torch.manual_seed(732)
    gate = HaltingGate(model_dim=6, bias_init=-2.0)
    init_tokens = torch.randn(2, 4, 6, requires_grad=True)
    gate(init_tokens).mean().backward()
    assert gate.proj.weight.grad is not None and gate.proj.weight.grad.abs().sum() > 0.0
    assert gate.proj.bias.grad is not None and gate.proj.bias.grad.abs().sum() > 0.0
    assert init_tokens.grad is not None and torch.isfinite(init_tokens.grad).all()

    # Once proj.weight is non-zero, non-zero gradients also reach norm.weight and tokens.
    gate.zero_grad(set_to_none=True)
    with torch.no_grad():
        gate.proj.weight.copy_(torch.linspace(-0.4, 0.5, 6).unsqueeze(0))
    active_tokens = torch.randn(2, 4, 6, requires_grad=True)
    probs = gate(active_tokens)
    assert ((probs > 0.0) & (probs < 1.0)).all()
    (probs * torch.linspace(0.5, 1.5, 8).view(2, 4, 1)).sum().backward()

    assert gate.proj.weight.grad is not None and gate.proj.weight.grad.abs().sum() > 0.0
    assert gate.proj.bias.grad is not None and gate.proj.bias.grad.abs().sum() > 0.0
    assert gate.norm.weight.grad is not None and gate.norm.weight.grad.abs().sum() > 0.0
    assert active_tokens.grad is not None and active_tokens.grad.abs().sum() > 0.0


@pytest.mark.parametrize("bad_dim", [0, -1, -16])
def test_invalid_model_dim_raises_value_error(bad_dim: int) -> None:
    """Non-positive model_dim raises ValueError."""
    with pytest.raises(ValueError, match="model_dim"):
        HaltingGate(model_dim=bad_dim)
