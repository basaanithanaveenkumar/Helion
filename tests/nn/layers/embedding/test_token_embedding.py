"""Unit tests for Helion's TokenEmbedding lookup layer."""

import pytest
import torch
import torch.nn as nn

from helion.core.registry import LAYERS
from helion.nn.layers.embedding.token_embedding import TokenEmbedding


def test_token_embedding_registered_in_layers_registry() -> None:
    """Spec §5 (M3 TokenEmbedding): registered in LAYERS under 'token_embedding'."""
    assert "token_embedding" in LAYERS
    assert LAYERS.get("token_embedding") is TokenEmbedding


def test_lookup_shapes_weight_property_and_gradient_flow() -> None:
    """Spec §5 (M3 TokenEmbedding): maps (B, T) -> (B, T, D) and exposes .weight Parameter."""
    torch.manual_seed(441)
    emb = TokenEmbedding(vocab_size=64, model_dim=16)

    assert isinstance(emb.weight, nn.Parameter)
    assert emb.weight.shape == (64, 16)

    input_ids = torch.tensor([[0, 5, 12, 63], [1, 5, 2, 10]], dtype=torch.int64)
    out = emb(input_ids)
    assert out.shape == (2, 4, 16)
    torch.testing.assert_close(out[0, 1], emb.weight[5], atol=0.0, rtol=0.0)

    out.pow(2).sum().backward()
    assert emb.weight.grad is not None
    assert torch.isfinite(emb.weight.grad).all()
    assert emb.weight.grad[5].abs().sum().item() > 0.0
    assert emb.weight.grad[3].abs().sum().item() == 0.0


def test_state_dict_round_trip_and_invalid_args() -> None:
    """Spec §5 (M3 TokenEmbedding): state_dict round-trips and bad dims raise ValueError."""
    torch.manual_seed(442)
    emb = TokenEmbedding(vocab_size=32, model_dim=8)
    ids = torch.tensor([[2, 7, 15]], dtype=torch.int64)
    ref = emb(ids).detach()

    cloned = TokenEmbedding(vocab_size=32, model_dim=8)
    cloned.load_state_dict(emb.state_dict())
    torch.testing.assert_close(cloned(ids), ref, atol=1e-6, rtol=1e-6)

    for bad_v, bad_d in ((0, 8), (-10, 8), (32, 0), (32, -4)):
        with pytest.raises(ValueError):
            TokenEmbedding(vocab_size=bad_v, model_dim=bad_d)


def test_token_embedding_autocast_preserves_bf16_output_and_fp32_master_grad() -> None:
    """Under bf16 autocast, TokenEmbedding emits bf16 while keeping fp32 master weight & grad."""
    torch.manual_seed(443)
    emb = TokenEmbedding(vocab_size=32, model_dim=16)
    ids = torch.tensor([[1, 4, 7, 12], [3, 4, 9, 2]], dtype=torch.int64)

    # Outside autocast: fp32 behavior is unchanged.
    out_fp32 = emb(ids)
    assert out_fp32.dtype == torch.float32
    assert emb.weight.dtype == torch.float32

    # Inside bf16 autocast: output is bf16 while master weight and grad remain fp32.
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out_bf16 = emb(ids)
    assert out_bf16.dtype == torch.bfloat16
    assert emb.weight.dtype == torch.float32
    torch.testing.assert_close(out_bf16.float(), out_fp32, atol=2e-2, rtol=2e-2)

    out_bf16.float().pow(2).sum().backward()
    assert emb.weight.grad is not None
    assert emb.weight.grad.dtype == torch.float32
    assert torch.isfinite(emb.weight.grad).all()
    assert emb.weight.grad[4].abs().sum().item() > 0.0

    # Meta device must not crash autocast availability check.
    with torch.device("meta"):
        meta_emb = TokenEmbedding(vocab_size=16, model_dim=8)
        meta_out = meta_emb(torch.empty((2, 4), dtype=torch.int64))
    assert meta_out.shape == (2, 4, 8)
