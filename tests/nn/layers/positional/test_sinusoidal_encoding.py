"""Unit tests for Helion's deterministic SinusoidalEncoding positional layer."""

import pytest
import torch

from helion.core.registry import LAYERS
from helion.nn.layers.positional.sinusoidal_encoding import SinusoidalEncoding


def test_sinusoidal_encoding_registered_in_layers_registry() -> None:
    """Spec §5 (M3 SinusoidalEncoding): registered in LAYERS as 'sinusoidal_encoding'."""
    assert "sinusoidal_encoding" in LAYERS
    assert LAYERS.get("sinusoidal_encoding") is SinusoidalEncoding


def test_trigonometric_norm_invariant_and_distinct_positions() -> None:
    """Spec §5 (M3 SinusoidalEncoding): adds deterministic sin/cos table with D/2 norm^2."""
    enc = SinusoidalEncoding(model_dim=16, max_seq_len=64, base=10000.0)
    assert sum(p.numel() for p in enc.parameters()) == 0

    zeros = torch.zeros(2, 10, 16)
    pe = enc(zeros)
    assert pe.shape == (2, 10, 16)

    # sin^2(theta_k) + cos^2(theta_k) == 1 across all D/2 frequency pairs -> sum(pe^2) == D/2.
    sq_norms = pe.pow(2).sum(dim=-1)
    torch.testing.assert_close(
        sq_norms,
        torch.full((2, 10), 8.0),
        atol=1e-5,
        rtol=1e-5,
    )
    # Distinct time steps receive distinct positional vectors.
    assert not torch.allclose(pe[:, 0, :], pe[:, 1, :], atol=1e-4)


def test_position_offset_matches_sliced_full_sequence_and_extends() -> None:
    """Spec §5 (M3 SinusoidalEncoding): position_offset aligns chunked and full encodings."""
    torch.manual_seed(411)
    enc = SinusoidalEncoding(model_dim=12, max_seq_len=16)
    tokens = torch.randn(2, 12, 12)

    full = enc(tokens, position_offset=0)
    chunk = enc(tokens[:, 5:, :], position_offset=5)
    # Identical sin/cos rows are added at offset 5..11 (fp32 ~1e-6).
    torch.testing.assert_close(chunk, full[:, 5:, :], atol=1e-6, rtol=1e-6)

    # Also check sequence exceeding initial max_seq_len if dynamically extended.
    small_enc = SinusoidalEncoding(model_dim=8, max_seq_len=4)
    long_out = small_enc(torch.zeros(1, 9, 8))
    assert long_out.shape == (1, 9, 8)
    torch.testing.assert_close(
        long_out.pow(2).sum(dim=-1),
        torch.full((1, 9), 4.0),
        atol=1e-5,
        rtol=1e-5,
    )


def test_additive_gradient_passthrough_and_dtype_preservation() -> None:
    """Spec §5 (M3 SinusoidalEncoding): preserves input dtype and passes gradients intact."""
    enc = SinusoidalEncoding(model_dim=8, max_seq_len=32)
    x_bf16 = torch.randn(2, 5, 8, dtype=torch.bfloat16)
    assert enc(x_bf16).dtype == torch.bfloat16

    x_grad = torch.randn(2, 5, 8, requires_grad=True)
    enc(x_grad).sum().backward()
    assert x_grad.grad is not None
    torch.testing.assert_close(x_grad.grad, torch.ones_like(x_grad), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    ("model_dim", "max_seq_len", "base"),
    [(0, 16, 10000.0), (-4, 16, 10000.0), (7, 16, 10000.0), (8, 0, 10000.0), (8, 16, 0.0)],
)
def test_invalid_init_or_forward_inputs_raise_value_error(
    model_dim: int,
    max_seq_len: int,
    base: float,
) -> None:
    """Spec §5 (M3 SinusoidalEncoding): odd/non-positive dims or bad args raise ValueError."""
    with pytest.raises(ValueError):
        SinusoidalEncoding(model_dim=model_dim, max_seq_len=max_seq_len, base=base)

    valid = SinusoidalEncoding(model_dim=8, max_seq_len=16)
    with pytest.raises(ValueError):
        valid(torch.randn(5, 8))  # 2D instead of 3D
    with pytest.raises(ValueError):
        valid(torch.randn(2, 5, 6))  # wrong model_dim
    with pytest.raises(ValueError):
        valid(torch.randn(2, 5, 8), position_offset=-1)
