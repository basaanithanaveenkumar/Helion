"""Unit tests for Helion's half-split RotaryEmbedding layer."""

import pytest
import torch
from torch import Tensor

from helion.nn.layers.positional import RotaryEmbedding


def _reference_half_split_rope(
    tokens: Tensor,
    base: float = 10000.0,
    position_offset: int = 0,
) -> Tensor:
    """Closed-form half-split RoPE reference on float64 for numerical verification."""
    seq_len = tokens.shape[2]
    head_dim = tokens.shape[3]
    half = head_dim // 2

    k = torch.arange(0, half, dtype=torch.float64)
    inv_freq = 1.0 / (base ** (2.0 * k / float(head_dim)))
    positions = torch.arange(position_offset, position_offset + seq_len, dtype=torch.float64)
    angles = torch.outer(positions, inv_freq)  # (T, head_dim // 2)

    cos = angles.cos().view(1, 1, seq_len, half)
    sin = angles.sin().view(1, 1, seq_len, half)

    tokens_f64 = tokens.to(torch.float64)
    x1 = tokens_f64[..., :half]
    x2 = tokens_f64[..., half:]
    rotated = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return rotated.to(tokens.dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_output_shape_and_dtype_preservation(dtype: torch.dtype) -> None:
    """Spec §5 (RotaryEmbedding): forward preserves (B, H, T, head_dim) shape and input dtype."""
    torch.manual_seed(11)
    rope = RotaryEmbedding(head_dim=8, max_seq_len=32)
    tokens = torch.randn(2, 3, 7, 8, dtype=dtype)

    out = rope(tokens)
    assert out.shape == (2, 3, 7, 8)
    assert out.dtype == dtype


def test_exact_half_split_rope_formula() -> None:
    """Spec §5 (RotaryEmbedding): matches cat([x1*cos - x2*sin, x2*cos + x1*sin], dim=-1)."""
    torch.manual_seed(22)
    rope = RotaryEmbedding(head_dim=6, max_seq_len=16, base=500.0)
    tokens = torch.randn(2, 4, 5, 6, dtype=torch.float32)

    out = rope(tokens, position_offset=0)
    expected = _reference_half_split_rope(tokens, base=500.0, position_offset=0)

    # fp32 trig and FMA rounding against fp64 analytical reference is within 1e-6.
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)
    # At position 0 (cos=1, sin=0), rotation is the exact identity transformation.
    torch.testing.assert_close(out[:, :, 0, :], tokens[:, :, 0, :], atol=1e-6, rtol=1e-6)


def test_l2_norm_preservation() -> None:
    """Spec §5 (RotaryEmbedding): orthogonal 2D plane rotations preserve last-dim L2 norm."""
    torch.manual_seed(33)
    rope = RotaryEmbedding(head_dim=16, max_seq_len=64, base=10000.0)
    tokens = torch.randn(3, 4, 12, 16, dtype=torch.float32)

    out = rope(tokens, position_offset=7)
    in_norms = torch.linalg.vector_norm(tokens, dim=-1)
    out_norms = torch.linalg.vector_norm(out, dim=-1)

    # Orthogonal rotation in fp32 preserves Euclidean norms to within ~1e-5.
    torch.testing.assert_close(out_norms, in_norms, atol=1e-5, rtol=1e-5)


def test_position_offset_matches_sliced_full_sequence() -> None:
    """Spec §5 (RotaryEmbedding): position_offset aligns chunked rotation with full sequence."""
    torch.manual_seed(44)
    rope = RotaryEmbedding(head_dim=12, max_seq_len=32, base=10000.0)
    tokens = torch.randn(2, 2, 11, 12, dtype=torch.float32)

    full_rotated = rope(tokens, position_offset=0)
    offset_rotated = rope(tokens[:, :, 4:, :], position_offset=4)

    # Same cached cos/sin rows are applied, so slices match within 1e-6.
    torch.testing.assert_close(offset_rotated, full_rotated[:, :, 4:, :], atol=1e-6, rtol=1e-6)


def test_dynamic_cache_extension_beyond_max_seq_len() -> None:
    """Spec §5 (RotaryEmbedding): dynamically extends cos/sin cache if offset + T > max_seq_len."""
    torch.manual_seed(55)
    rope = RotaryEmbedding(head_dim=8, max_seq_len=4, base=1000.0)

    long_tokens = torch.randn(1, 2, 9, 8, dtype=torch.float32)
    out_long = rope(long_tokens, position_offset=0)
    expected_long = _reference_half_split_rope(long_tokens, base=1000.0, position_offset=0)
    # fp32 trig match after dynamic cache growth.
    torch.testing.assert_close(out_long, expected_long, atol=1e-6, rtol=1e-6)

    offset_tokens = torch.randn(1, 2, 5, 8, dtype=torch.float32)
    out_offset = rope(offset_tokens, position_offset=12)
    expected_offset = _reference_half_split_rope(offset_tokens, base=1000.0, position_offset=12)
    torch.testing.assert_close(out_offset, expected_offset, atol=1e-6, rtol=1e-6)


def test_relative_position_dot_product_invariance() -> None:
    """Spec §5 (RotaryEmbedding): <R_i q, R_j k> depends only on relative offset j - i."""
    torch.manual_seed(66)
    rope = RotaryEmbedding(head_dim=10, max_seq_len=32, base=10000.0)
    q_vec = torch.randn(1, 1, 1, 10, dtype=torch.float32)
    k_vec = torch.randn(1, 1, 1, 10, dtype=torch.float32)

    q_at_2 = rope(q_vec, position_offset=2)
    k_at_7 = rope(k_vec, position_offset=7)
    score_a = (q_at_2 * k_at_7).sum()

    q_at_11 = rope(q_vec, position_offset=11)
    k_at_16 = rope(k_vec, position_offset=16)
    score_b = (q_at_11 * k_at_16).sum()

    # Relative shift invariance holds up to fp32 trigonometric accumulation (~1e-5).
    torch.testing.assert_close(score_a, score_b, atol=1e-5, rtol=1e-5)


def test_gradient_flow_and_determinism() -> None:
    """Spec §5 (RotaryEmbedding): supports clean backward gradients and deterministic outputs."""
    torch.manual_seed(77)
    rope = RotaryEmbedding(head_dim=8, max_seq_len=16)
    tokens = torch.randn(2, 2, 6, 8, requires_grad=True)

    out_first = rope(tokens, position_offset=3)
    out_second = rope(tokens.detach(), position_offset=3)
    assert torch.equal(out_first.detach(), out_second)

    upstream = torch.randn_like(out_first)
    (out_first * upstream).sum().backward()
    assert tokens.grad is not None
    assert torch.isfinite(tokens.grad).all()
    # Transpose of orthogonal rotation also preserves L2 norm of upstream gradients (~1e-5).
    torch.testing.assert_close(
        torch.linalg.vector_norm(tokens.grad, dim=-1),
        torch.linalg.vector_norm(upstream, dim=-1),
        atol=1e-5,
        rtol=1e-5,
    )


@pytest.mark.parametrize(
    ("head_dim", "max_seq_len", "base"),
    [
        (0, 16, 10000.0),
        (-4, 16, 10000.0),
        (1, 16, 10000.0),
        (7, 16, 10000.0),
        (8, 0, 10000.0),
        (8, -5, 10000.0),
        (8, 16, 0.0),
        (8, 16, -100.0),
    ],
)
def test_invalid_constructor_args_raise_value_error(
    head_dim: int,
    max_seq_len: int,
    base: float,
) -> None:
    """Spec §5 (RotaryEmbedding): invalid head_dim, max_seq_len, or base raises ValueError."""
    with pytest.raises(ValueError):
        RotaryEmbedding(head_dim=head_dim, max_seq_len=max_seq_len, base=base)


def test_invalid_forward_inputs_raise_value_error() -> None:
    """Spec §5 (RotaryEmbedding): bad rank, head_dim, or negative offset raises ValueError."""
    rope = RotaryEmbedding(head_dim=8, max_seq_len=16)

    with pytest.raises(ValueError):
        rope(torch.randn(2, 5, 8))  # 3D instead of 4D

    with pytest.raises(ValueError):
        rope(torch.randn(1, 2, 3, 5, 8))  # 5D instead of 4D

    with pytest.raises(ValueError):
        rope(torch.randn(2, 3, 5, 6))  # last dim 6 != head_dim 8

    with pytest.raises(ValueError):
        rope(torch.randn(2, 3, 5, 8), position_offset=-1)
