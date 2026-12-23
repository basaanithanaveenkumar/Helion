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
