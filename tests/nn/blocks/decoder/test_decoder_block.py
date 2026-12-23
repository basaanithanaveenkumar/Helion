"""Unit tests for Helion's Pre-RMSNorm DecoderBlock (dense SwiGLU and DeepSeekMoE)."""

import torch

from helion.core.registry import BLOCKS
from helion.nn.blocks.decoder.decoder_block import DecoderBlock


def test_decoder_block_registered_in_blocks_registry() -> None:
    """Spec §5 (M3 DecoderBlock): DecoderBlock is registered in BLOCKS as 'decoder_block'."""
    assert "decoder_block" in BLOCKS
    assert BLOCKS.get("decoder_block") is DecoderBlock


def test_dense_decoder_block_outputs_and_diagnostics() -> None:
    """Spec §5 (M3 DecoderBlock): dense block returns diagnostics with expert_load=None."""
    torch.manual_seed(461)
    block = DecoderBlock(
        model_dim=32,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_dim=64,
        use_moe=False,
        use_qk_norm=True,
        use_rope=True,
    )
    block.eval()
    tokens = torch.randn(2, 6, 32)
    res = block(tokens)

    expected_keys = {
        "output",
        "weights",
        "attention_logit_max",
        "act_rms",
        "act_max_over_rms",
        "expert_load",
        "seq_aux_loss",
    }
    assert expected_keys.issubset(res.keys())
    assert res["output"].shape == (2, 6, 32)
    assert res["weights"].shape == (2, 4, 6, 6)
    assert res["attention_logit_max"].shape == ()
    assert res["act_rms"].shape == () and res["act_rms"].item() > 0.0
    assert res["act_max_over_rms"].shape == () and res["act_max_over_rms"].item() >= 1.0
    assert res["expert_load"] is None
    assert res["seq_aux_loss"].shape == () and res["seq_aux_loss"].item() == 0.0


def test_moe_decoder_block_logit_softcap_and_causal_invariance() -> None:
    """Spec §5 (M3 DecoderBlock): MoE mode populates expert_load; softcap & causality hold."""
    torch.manual_seed(462)
    cap = 4.0
    block = DecoderBlock(
        model_dim=32,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_dim=64,
        use_moe=True,
        num_routed_experts=4,
        num_shared_experts=1,
        top_k=2,
        expert_hidden_dim=24,
        logit_softcap=cap,
    )
    block.eval()

    tokens = torch.randn(2, 6, 32) * 50.0
    res = block(tokens)
    assert res["expert_load"] is not None
    assert res["expert_load"].shape == (4,)
    assert res["seq_aux_loss"].item() >= 0.0
    assert res["attention_logit_max"].item() <= cap + 1e-5

    # Causal invariance: perturbing t >= 3 leaves t < 3 output unchanged (~1e-5 fp32).
    perturbed = tokens.clone()
    perturbed[:, 3:, :] += 200.0
    res_pert = block(perturbed)
    torch.testing.assert_close(
        res_pert["output"][:, :3, :],
        res["output"][:, :3, :],
        atol=1e-5,
        rtol=1e-5,
    )


def test_gradient_flow_and_state_dict_round_trip() -> None:
    """Spec §5 (M3 DecoderBlock): gradients reach all active params and state_dict loads."""
    torch.manual_seed(463)
    block = DecoderBlock(
        model_dim=24,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_dim=48,
        use_moe=True,
        num_routed_experts=3,
        top_k=3,
        expert_hidden_dim=16,
    )
    block.eval()
    tokens = torch.randn(2, 5, 24, requires_grad=True)
    res = block(tokens)
    (res["output"].pow(2).mean() + 0.01 * res["seq_aux_loss"]).backward()

    assert tokens.grad is not None and torch.isfinite(tokens.grad).all()
    for name, param in block.named_parameters():
        assert param.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(param.grad).all()

    cloned = DecoderBlock(
        model_dim=24,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_dim=48,
        use_moe=True,
        num_routed_experts=3,
        top_k=3,
        expert_hidden_dim=16,
    )
    cloned.load_state_dict(block.state_dict())
    cloned.eval()
    torch.testing.assert_close(
        cloned(tokens.detach())["output"],
        res["output"].detach(),
        atol=1e-6,
        rtol=1e-6,
    )
