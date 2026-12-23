"""Unit tests for AttentionBase mask, head-splitting, and attention helpers."""

import pytest
import torch

from helion.nn.layers.attention.attention_base import AttentionBase


def test_init_and_validate_tokens() -> None:
    """AttentionBase validates constructor arguments and 3D token shapes."""
    with pytest.raises(ValueError):
        AttentionBase(model_dim=0, num_heads=2)
    with pytest.raises(ValueError):
        AttentionBase(model_dim=8, num_heads=0)
    with pytest.raises(ValueError):
        AttentionBase(model_dim=8, num_heads=2, dropout=1.0)

    base = AttentionBase(model_dim=8, num_heads=2, dropout=0.0, is_causal=True)
    base._validate_tokens(torch.zeros(2, 4, 8))
    with pytest.raises(ValueError, match="3D"):
        base._validate_tokens(torch.zeros(2, 8))
    with pytest.raises(ValueError, match="model_dim=8"):
        base._validate_tokens(torch.zeros(2, 4, 6))


def test_split_heads_and_causal_mask() -> None:
    """_split_heads reshapes to (B, H, T, d) and _build_causal_mask masks future positions."""
    base = AttentionBase(model_dim=8, num_heads=2)
    tokens = torch.arange(2 * 3 * 8, dtype=torch.float32).view(2, 3, 8)
    split = base._split_heads(tokens, num_heads=2, head_dim=4)
    assert split.shape == (2, 2, 3, 4)
    assert torch.equal(split[0, 1, 2], tokens[0, 2, 4:8])

    causal = base._build_causal_mask(seq_len=3, device=torch.device("cpu"), dtype=torch.float32)
    assert causal.shape == (1, 1, 3, 3)
    assert float(causal[0, 0, 2, 1].item()) == 0.0
    assert float(causal[0, 0, 0, 2].item()) == float("-inf")


def test_prepare_and_combine_masks() -> None:
    """_prepare_mask normalizes bool/float masks, rejects bad masks, and combines them."""
    base = AttentionBase(model_dim=8, num_heads=2)
    dev = torch.device("cpu")
    assert base._prepare_mask(None, 2, 3, dev, torch.float32) is None

    bool_2d = torch.tensor([[True, True, False], [True, False, False]])
    add_2d = base._prepare_mask(bool_2d, 2, 3, dev, torch.float32)
    assert add_2d is not None and add_2d.shape == (2, 1, 1, 3)
    assert float(add_2d[0, 0, 0, 1].item()) == 0.0
    assert float(add_2d[0, 0, 0, 2].item()) == float("-inf")

    float_sq = torch.zeros(3, 3)
    add_sq = base._prepare_mask(float_sq, 2, 3, dev, torch.float32)
    assert add_sq is not None and add_sq.shape == (1, 1, 3, 3)
    combined = base._combine_masks(add_2d, add_sq)
    assert combined is not None and combined.shape == (2, 1, 3, 3)
    assert base._combine_masks(None, add_sq) is add_sq
    assert base._combine_masks(add_2d, None) is add_2d

    with pytest.raises(ValueError, match="bool or floating"):
        base._prepare_mask(torch.ones(2, 3, dtype=torch.long), 2, 3, dev, torch.float32)
    with pytest.raises(ValueError, match="Unsupported bool"):
        base._prepare_mask(torch.ones(2, 3, 3, 3, dtype=torch.bool), 2, 3, dev, torch.float32)
    with pytest.raises(ValueError, match="Unsupported floating"):
        base._prepare_mask(torch.zeros(2, 3), 2, 3, dev, torch.float32)


def test_compute_attention_and_softcap_nan_safety() -> None:
    """_compute_attention_with_stats enforces tanh softcap and zeroes fully masked rows."""
    base = AttentionBase(model_dim=8, num_heads=2, dropout=0.0)
    base.eval()
    q = torch.full((1, 2, 3, 4), 5.0)
    k = torch.full((1, 2, 3, 4), 5.0)
    v = torch.arange(24, dtype=torch.float32).view(1, 2, 3, 4)
    causal = base._build_causal_mask(3, torch.device("cpu"), torch.float32)

    attended, weights, logit_max = base._compute_attention_with_stats(
        q, k, v, scale=0.5, mask=causal, logit_softcap=2.0
    )
    assert attended.shape == (1, 2, 3, 4)
    assert weights.shape == (1, 2, 3, 3)
    assert float(logit_max.item()) <= 2.0 + 1e-6
    assert float(weights[0, 0, 0, 1].item()) == 0.0
    assert torch.allclose(weights.sum(dim=-1), torch.ones(1, 2, 3), atol=1e-5)

    all_masked = torch.full((1, 1, 3, 3), float("-inf"))
    out_zero, w_zero = base._compute_attention(q, k, v, scale=0.5, mask=all_masked)
    assert not torch.isnan(w_zero).any()
    assert torch.count_nonzero(out_zero).item() == 0
