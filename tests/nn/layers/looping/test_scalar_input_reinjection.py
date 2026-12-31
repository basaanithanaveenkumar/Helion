"""Unit tests for ScalarInputReinjection."""

import pytest
import torch

from helion.core.registry import LAYERS
from helion.nn.layers.looping.scalar_input_reinjection import ScalarInputReinjection


def test_registered_in_layers() -> None:
    """ScalarInputReinjection is registered under 'scalar_input_reinjection'."""
    assert LAYERS.get("scalar_input_reinjection") is ScalarInputReinjection


def test_port_specs() -> None:
    """Declares expected input_ports and output_ports."""
    in_names = [p.name for p in ScalarInputReinjection.input_ports]
    out_names = [p.name for p in ScalarInputReinjection.output_ports]
    assert in_names == ["state", "input"]
    assert out_names == ["tokens"]


def test_exact_blending_math() -> None:
    """Forward computes w * input + (1 - w) * state where w == init_weight."""
    torch.manual_seed(0)
    layer = ScalarInputReinjection(init_weight=0.25, learnable=True)
    state = torch.randn(2, 4, 8)
    inp = torch.randn(2, 4, 8)

    out = layer(state=state, input=inp)
    expected = 0.25 * inp + 0.75 * state

    assert out.shape == (2, 4, 8)
    assert torch.allclose(layer.weight, torch.tensor(0.25), atol=1e-6)
    assert torch.allclose(out, expected, atol=1e-6)


def test_learnable_true_has_parameter_and_grad() -> None:
    """learnable=True exposes weight_logit as an nn.Parameter with gradient flow."""
    torch.manual_seed(1)
    layer = ScalarInputReinjection(init_weight=0.6, learnable=True)
    param_names = [name for name, _ in layer.named_parameters()]
    assert "weight_logit" in param_names

    state = torch.randn(2, 3, 4, requires_grad=True)
    inp = torch.randn(2, 3, 4, requires_grad=True)
    out = layer(state=state, input=inp)
    out.sum().backward()

    weight_param = dict(layer.named_parameters())["weight_logit"]
    assert weight_param.grad is not None
    assert torch.isfinite(weight_param.grad).all()
    assert state.grad is not None and inp.grad is not None


def test_learnable_false_registers_buffer_without_params() -> None:
    """learnable=False registers weight_logit as a buffer with no trainable parameters."""
    layer = ScalarInputReinjection(init_weight=0.4, learnable=False)
    assert list(layer.parameters()) == []
    buffer_names = [name for name, _ in layer.named_buffers()]
    assert "weight_logit" in buffer_names
    assert torch.allclose(layer.weight, torch.tensor(0.4), atol=1e-6)


@pytest.mark.parametrize("bad_weight", [0.0, 1.0, -0.5, 1.5, True, False])
def test_invalid_init_weight_raises_value_error(bad_weight: object) -> None:
    """init_weight outside (0, 1) or bool raises ValueError."""
    with pytest.raises(ValueError):
        ScalarInputReinjection(init_weight=bad_weight)  # type: ignore[arg-type]
