"""Unit tests for NormalizedAdd (Dory 1.0-style) recurrent input-injection layer."""

import pytest
import torch

from helion.core.ports.port_spec import PortSpec
from helion.core.ports.port_validator import PortValidator
from helion.core.registry import LAYERS
from helion.nn.layers.looping.normalized_add import NormalizedAdd


def test_normalized_add_registry_ports_and_parameter_free() -> None:
    """Requirement: §9.3 — 'normalized_add' in LAYERS, (state, input)->tokens, 0 parameters."""
    assert "normalized_add" in LAYERS
    assert LAYERS.get("normalized_add") is NormalizedAdd
    layer = LAYERS.build({"type": "normalized_add", "eps": 1e-5, "scale": 2.0})
    assert isinstance(layer, NormalizedAdd)
    assert list(layer.parameters()) == []
    assert list(layer.buffers()) == []
    assert layer.input_ports == (
        PortSpec("state", ("B", "T", "D"), "floating"),
        PortSpec("input", ("B", "T", "D"), "floating"),
    )
    assert layer.output_ports == (PortSpec("tokens", ("B", "T", "D"), "floating"),)


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.5, 4.0])
def test_normalized_add_hand_worked_and_output_l2_norm_equals_scale(scale: float) -> None:
    """Requirement: §9.3 — u = scale * L2Norm(state + input) has exact L2 norm == scale over D."""
    layer = NormalizedAdd(eps=1e-6, scale=scale)
    PortValidator.attach_hooks(layer, layer.input_ports, layer.output_ports, "inject")

    # [1, 2] + [2, 2] = [3, 4], L2 norm = 5 -> normalized is [0.6, 0.8] * scale.
    state = torch.tensor([[[1.0, 2.0]]], dtype=torch.float32)
    anchor = torch.tensor([[[2.0, 2.0]]], dtype=torch.float32)
    hand_out = layer(state=state, input=anchor)
    expected = torch.tensor([[[0.6 * scale, 0.8 * scale]]], dtype=torch.float32)
    # fp32 division by 5.0 is accurate within ~1e-7.
    torch.testing.assert_close(hand_out, expected, atol=1e-6, rtol=1e-6)

    torch.manual_seed(821)
    s_batch = torch.randn(2, 5, 8, dtype=torch.float32) * 3.0 + 0.5
    x_batch = torch.randn(2, 5, 8, dtype=torch.float32) * 2.0 - 0.5
    out = layer(state=s_batch, input=x_batch)
    assert out.shape == (2, 5, 8)
    norms = out.norm(p=2.0, dim=-1)
    torch.testing.assert_close(norms, torch.full_like(norms, scale), atol=1e-6, rtol=1e-6)


def test_normalized_add_cancelling_inputs_dtype_determinism_and_grads() -> None:
    """Requirement: §9.3 — cancelling inputs stay finite, bf16 preserves dtype, grads flow."""
    layer = NormalizedAdd(eps=1e-6, scale=2.0)
    torch.manual_seed(822)
    base = torch.randn(2, 3, 4)
    cancelled = layer(state=base, input=-base)
    assert torch.isfinite(cancelled).all()
    torch.testing.assert_close(cancelled, torch.zeros_like(cancelled), atol=1e-7, rtol=1e-7)
    assert torch.equal(layer(state=base, input=base), layer(state=base, input=base))

    bf16_s = torch.tensor([[[100.0, 200.0]]], dtype=torch.bfloat16)
    bf16_x = torch.tensor([[[200.0, 200.0]]], dtype=torch.bfloat16)
    bf16_out = layer(state=bf16_s, input=bf16_x)
    assert bf16_out.dtype == torch.bfloat16
    # bf16 7-bit mantissa has ~1e-2 rounding step.
    torch.testing.assert_close(
        bf16_out, torch.tensor([[[1.2, 1.6]]], dtype=torch.bfloat16), atol=2e-2, rtol=2e-2
    )

    s_grad = torch.tensor([[[1.0, 2.0]]], requires_grad=True)
    x_grad = torch.tensor([[[2.0, 2.0]]], requires_grad=True)
    (layer(state=s_grad, input=x_grad) * torch.tensor([[[1.0, -0.5]]])).sum().backward()
    assert s_grad.grad is not None and torch.isfinite(s_grad.grad).all()
    assert x_grad.grad is not None and torch.isfinite(x_grad.grad).all()


@pytest.mark.parametrize(
    ("eps", "scale", "match"),
    [(0.0, 1.0, "eps"), (-1e-6, 1.0, "eps"), (1e-6, 0.0, "scale"), (1e-6, -2.0, "scale")],
)
def test_normalized_add_non_positive_eps_or_scale_raises_value_error(
    eps: float, scale: float, match: str
) -> None:
    """Requirement: §9.3 — non-positive eps or scale raises ValueError."""
    with pytest.raises(ValueError, match=match):
        NormalizedAdd(eps=eps, scale=scale)
