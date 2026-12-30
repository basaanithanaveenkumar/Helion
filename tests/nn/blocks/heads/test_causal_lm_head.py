"""Unit tests for Helion's CausalLmHead (final RMSNorm + optional weight tying)."""

import pytest
import torch

from helion.core.registry import BLOCKS
from helion.nn.blocks.heads.causal_lm_head import CausalLmHead
from helion.nn.layers.embedding.token_embedding import TokenEmbedding


def test_causal_lm_head_registered_in_blocks_registry() -> None:
    """Spec §5 (M3 CausalLmHead): registered in BLOCKS under 'causal_lm_head'."""
    assert "causal_lm_head" in BLOCKS
    assert BLOCKS.get("causal_lm_head") is CausalLmHead


def test_untied_and_tied_weight_shapes_and_gradient_sharing() -> None:
    """Spec §5 (M3 CausalLmHead): outputs (B, T, V) unbiased logits with optional tying."""
    torch.manual_seed(471)
    model_dim, vocab_size = 16, 48

    untied = CausalLmHead(model_dim=model_dim, vocab_size=vocab_size)
    # RMSNorm (model_dim) + unbiased Linear (vocab_size * model_dim).
    assert sum(p.numel() for p in untied.parameters()) == model_dim + vocab_size * model_dim

    hidden = torch.randn(2, 5, model_dim, requires_grad=True)
    logits = untied(hidden)
    assert logits.shape == (2, 5, vocab_size)
    logits.pow(2).mean().backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()

    emb = TokenEmbedding(vocab_size=vocab_size, model_dim=model_dim)
    tied = CausalLmHead(model_dim=model_dim, vocab_size=vocab_size, tie_weight=emb.weight)
    unique_params = {id(p): p for p in [*emb.parameters(), *tied.parameters()]}
    assert sum(p.numel() for p in unique_params.values()) == model_dim + vocab_size * model_dim

    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.int64)
    tied_logits = tied(emb(ids))
    tied_logits.sum().backward()
    assert emb.weight.grad is not None and torch.isfinite(emb.weight.grad).all()


@pytest.mark.parametrize(("model_dim", "vocab_size"), [(0, 32), (-8, 32), (16, 0), (16, -5)])
def test_invalid_causal_lm_head_args_raise_value_error(
    model_dim: int,
    vocab_size: int,
) -> None:
    """Spec §5 (M3 CausalLmHead): non-positive dimensions raise ValueError."""
    with pytest.raises(ValueError):
        CausalLmHead(model_dim=model_dim, vocab_size=vocab_size)


def test_causal_lm_head_use_norm_false_skips_internal_rms_norm() -> None:
    """Spec §9.3: use_norm=False sets final_norm=None to avoid double RMSNorm after OutputNorm."""
    torch.manual_seed(472)
    head = CausalLmHead(model_dim=16, vocab_size=32, use_norm=False)
    assert head.final_norm is None
    assert head.lm_head is not None
    assert sum(p.numel() for p in head.parameters()) == 32 * 16

    hidden = torch.randn(2, 4, 16)
    assert torch.equal(head(hidden), head.lm_head(hidden))
    torch.testing.assert_close(head(2.0 * hidden), 2.0 * head(hidden), atol=1e-6, rtol=1e-6)


def test_causal_lm_head_weight_property_untied_and_tied_keeps_state_dict() -> None:
    """CausalLmHead.weight exposes active parameter for both untied and tied modes."""
    untied = CausalLmHead(model_dim=16, vocab_size=32)
    assert untied.lm_head is not None
    assert untied.weight is untied.lm_head.weight
    assert isinstance(untied.weight, torch.nn.Parameter)
    assert set(untied.state_dict().keys()) == {"final_norm.weight", "lm_head.weight"}

    emb = TokenEmbedding(vocab_size=32, model_dim=16)
    tied = CausalLmHead(model_dim=16, vocab_size=32, tie_weight=emb.weight)
    assert tied.weight is emb.weight
    assert isinstance(tied.weight, torch.nn.Parameter)
    assert set(tied.state_dict().keys()) == {"final_norm.weight", "_tied_weight"}
    assert "weight" not in untied.state_dict()
    assert "weight" not in tied.state_dict()
