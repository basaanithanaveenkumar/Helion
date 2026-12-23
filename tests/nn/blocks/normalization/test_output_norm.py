"""Unit tests for Section 9.3 OutputNorm registry, ports, RMSNorm parity, and dtype safety."""

import pytest
import torch

from helion.core.ports.port_spec import PortSpec
from helion.core.ports.port_validator import PortValidator
from helion.core.registry import BLOCKS
from helion.nn.blocks.normalization.output_norm import OutputNorm
from helion.nn.layers.normalization.rms_norm import RMSNorm


def test_output_norm_registered_and_declares_section_9_3_ports() -> None:
    """Requirement: §9.3 — registered as 'output_norm' in BLOCKS with tokens -> tokens ports."""
    assert "output_norm" in BLOCKS
    assert BLOCKS.get("output_norm") is OutputNorm
    assert OutputNorm.input_ports == (PortSpec("tokens", ("B", "T", "D"), "floating"),)
    assert OutputNorm.output_ports == (PortSpec("tokens", ("B", "T", "D"), "floating"),)

    built = BLOCKS.build({"type": "output_norm", "model_dim": 16, "eps": 1e-5})
    assert isinstance(built, OutputNorm)
    assert built.norm.eps == 1e-5


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_output_norm_matches_rms_norm_and_preserves_dtype(dtype: torch.dtype) -> None:
    """Requirement: §9.3 — matches RMSNorm on (B, T, D), preserves fp32/bf16, and flows grads."""
    torch.manual_seed(201)
    gain = torch.linspace(0.5, 1.5, 16, dtype=dtype)
    block = OutputNorm(model_dim=16, eps=1e-5).to(dtype=dtype)
    ref = RMSNorm(dim=16, eps=1e-5).to(dtype=dtype)
    with torch.no_grad():
        block.norm.weight.copy_(gain)
        ref.weight.copy_(gain)
    PortValidator.attach_hooks(block, block.input_ports, block.output_ports, "output_norm")

    tokens = torch.randn(2, 5, 16, dtype=dtype, requires_grad=True)
    out = block(tokens)
    assert out.shape == (2, 5, 16)
    assert out.dtype == dtype
    assert torch.equal(out, ref(tokens.detach()))

    out.float().sum().backward()
    assert tokens.grad is not None and torch.isfinite(tokens.grad).all()
    assert block.norm.weight.grad is not None and torch.isfinite(block.norm.weight.grad).all()


def test_output_norm_invalid_args_or_trailing_dim_raise_value_error() -> None:
    """Requirement: §9.3 — non-positive model_dim/eps or mismatched D raises ValueError."""
    with pytest.raises(ValueError, match="dim"):
        OutputNorm(model_dim=0)
    with pytest.raises(ValueError, match="eps"):
        OutputNorm(model_dim=16, eps=0.0)

    block = OutputNorm(model_dim=16)
    with pytest.raises(ValueError, match="16"):
        block(torch.randn(2, 5, 8))
