"""Unit tests for residual Add layer registration, ports, forward, and shape guard."""

import pytest
import torch

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS
from helion.nn.layers.residual.add import Add


def test_add_registered_and_declares_ports() -> None:
    """Add is registered under LAYERS as 'add' and declares matching input/output ports."""
    assert "add" in LAYERS
    assert LAYERS.get("add") is Add
    layer = LAYERS.build({"type": "add"})
    assert isinstance(layer, Add)
    assert layer.input_ports == (
        PortSpec("left", ("B", "T", "D"), "floating"),
        PortSpec("right", ("B", "T", "D"), "floating"),
    )
    assert layer.output_ports == (PortSpec("output", ("B", "T", "D"), "floating"),)


def test_add_exact_sum_and_gradient_flow() -> None:
    """Add returns exact element-wise sum and propagates unit gradients to both inputs."""
    layer = Add()
    left = torch.tensor([[[1.0, -2.0], [3.5, 4.0]]], requires_grad=True)
    right = torch.tensor([[[0.5, 2.0], [-1.5, 1.0]]], requires_grad=True)
    out = layer(left, right)
    expected = torch.tensor([[[1.5, 0.0], [2.0, 5.0]]])
    assert torch.allclose(out, expected)

    out.sum().backward()
    assert left.grad is not None and torch.equal(left.grad, torch.ones_like(left))
    assert right.grad is not None and torch.equal(right.grad, torch.ones_like(right))


@pytest.mark.parametrize(
    ("left_shape", "right_shape"),
    [
        ((2, 4, 8), (1, 4, 8)),
        ((2, 4, 8), (2, 1, 8)),
        ((2, 4, 8), (2, 4, 4)),
        ((2, 4, 8), (4, 8)),
    ],
)
def test_add_rejects_mismatched_shapes_without_broadcasting(
    left_shape: tuple[int, ...],
    right_shape: tuple[int, ...],
) -> None:
    """Add raises ValueError on any shape mismatch instead of implicitly broadcasting."""
    layer = Add()
    with pytest.raises(ValueError, match="identical shapes"):
        layer(torch.zeros(*left_shape), torch.zeros(*right_shape))
