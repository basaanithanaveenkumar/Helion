"""Unit tests for ``ValueHead`` critic projection block."""

import pytest
import torch

from helion.core.registry import BLOCKS
from helion.nn.blocks.heads.value_head import ValueHead


def test_value_head_registered_in_blocks() -> None:
    """Verify ``ValueHead`` is registered under ``value_head`` in ``BLOCKS``."""
    assert BLOCKS.get("value_head") is ValueHead


def test_value_head_forward_shape_and_grad_flow() -> None:
    """Verify ``(B, T, D) -> (B, T)`` projection and gradient flow to inputs and weights."""
    torch.manual_seed(7)
    head = ValueHead(model_dim=16, bias=True, init_std=0.02)
    tokens = torch.randn(3, 5, 16, requires_grad=True)

    values = head(tokens)

    assert values.shape == (3, 5)
    assert torch.isfinite(values).all()
    values.sum().backward()
    assert tokens.grad is not None
    assert torch.isfinite(tokens.grad).all()
    assert head.projection.weight.grad is not None
    assert head.projection.bias is not None
    assert head.projection.bias.grad is not None


def test_value_head_invalid_input_rank_or_dim_raises() -> None:
    """Verify non-3D inputs or mismatched trailing hidden dim raise ``ValueError``."""
    head = ValueHead(model_dim=8)
    with pytest.raises(ValueError, match="Expected tokens"):
        head(torch.randn(2, 8))
    with pytest.raises(ValueError, match="Expected tokens"):
        head(torch.randn(2, 4, 10))


def test_value_head_invalid_init_args_raise() -> None:
    """Verify ``model_dim < 1`` and ``init_std <= 0`` raise ``ValueError``."""
    with pytest.raises(ValueError, match="model_dim"):
        ValueHead(model_dim=0)
    with pytest.raises(ValueError, match="init_std"):
        ValueHead(model_dim=8, init_std=0.0)
    with pytest.raises(ValueError, match="init_std"):
        ValueHead(model_dim=8, init_std=-0.1)
