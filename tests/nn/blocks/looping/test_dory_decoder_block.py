"""Unit tests for DoryDecoderBlock."""

import torch

from helion.core.registry import BLOCKS
from helion.nn.blocks.looping.dory_decoder_block import DoryDecoderBlock


def test_dory_decoder_block_registered() -> None:
    """DoryDecoderBlock is registered in BLOCKS under 'dory_decoder_block'."""
    assert "dory_decoder_block" in BLOCKS
    assert BLOCKS.get("dory_decoder_block") is DoryDecoderBlock


def test_dory_decoder_block_no_double_residual_dense() -> None:
    """At zero-init conditioning, output matches exact single-residual pre-RMSNorm block."""
    torch.manual_seed(0)
    block = DoryDecoderBlock(
        model_dim=16,
        num_heads=2,
        num_kv_heads=2,
        ffn_hidden_dim=32,
        d_cond=8,
        low_rank=4,
        use_moe=False,
        max_seq_len=16,
    )
    tokens = torch.randn(2, 5, 16)
    cond = torch.randn(1, 1, 8)
    out = block(tokens, cond)

    attn_ref = block.attention(block.attn_norm(tokens))["output"]
    mid_ref = tokens + attn_ref
    expected = mid_ref + block.ffn(block.ffn_norm(mid_ref))
    assert torch.allclose(out["output"], expected, atol=1e-6)
    assert out["expert_load"] is None
    assert out["seq_aux_loss"].item() == 0.0
    assert out["weights"].shape == (2, 2, 5, 5)


def test_dory_decoder_block_moe_diagnostics_and_backward() -> None:
    """MoE DoryDecoderBlock emits expert_load, seq_aux_loss, and supports backward."""
    torch.manual_seed(0)
    block = DoryDecoderBlock(
        model_dim=16,
        num_heads=2,
        num_kv_heads=2,
        ffn_hidden_dim=32,
        d_cond=8,
        low_rank=4,
        use_moe=True,
        num_routed_experts=4,
        num_shared_experts=1,
        top_k=2,
        expert_hidden_dim=16,
        max_seq_len=16,
    )
    tokens = torch.randn(2, 4, 16, requires_grad=True)
    cond = torch.randn(1, 1, 8, requires_grad=True)
    out = block(tokens, cond)

    assert out["expert_load"] is not None
    assert out["expert_load"].shape == (4,)
    assert out["seq_aux_loss"].ndim == 0

    (out["output"].sum() + out["seq_aux_loss"]).backward()
    assert tokens.grad is not None and tokens.grad.abs().sum() > 0
    assert block.attn_cond.out.weight.grad is not None
    assert block.ffn_cond.out.weight.grad is not None
