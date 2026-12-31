"""Unit tests for DeepSeekMtpHead (Section 10 blind spec verification)."""

import pytest
import torch
from torch import Tensor

from helion.core.registry import BLOCKS
from helion.nn.blocks.heads.deepseek_mtp_head import DeepSeekMtpHead
from helion.nn.layers.positional.rotary_embedding import RotaryEmbedding


def _make_head(
    *,
    share_weights: bool = False,
    num_offsets: int = 3,
    num_layers_per_stage: int = 1,
    loop_counts: list[int] | None = None,
    use_gradient_checkpointing: bool = False,
    use_elr: bool = False,
    d_cond: int = 16,
    low_rank: int = 8,
) -> DeepSeekMtpHead:
    """Construct a small deterministic DeepSeekMtpHead for CPU unit tests."""
    torch.manual_seed(11)
    return DeepSeekMtpHead(
        model_dim=32,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_dim=64,
        num_offsets=num_offsets,
        num_layers_per_stage=num_layers_per_stage,
        share_weights=share_weights,
        loop_counts=loop_counts,
        max_seq_len=64,
        flash_attention="off",
        use_gradient_checkpointing=use_gradient_checkpointing,
        use_elr=use_elr,
        d_cond=d_cond,
        low_rank=low_rank,
    )


def test_registered_and_ports() -> None:
    """DeepSeekMtpHead is registered under 'deepseek_mtp_head' with exact ports."""
    assert BLOCKS.get("deepseek_mtp_head") is DeepSeekMtpHead
    assert tuple(p.name for p in DeepSeekMtpHead.input_ports) == (
        "hidden_states",
        "token_embeddings",
    )
    assert tuple(p.name for p in DeepSeekMtpHead.output_ports) == ("mtp_hidden_states",)


def test_unrolled_and_shared_structure_defaults() -> None:
    """Unrolled chained vs shared looped modes initialize stages, embeddings, and no ELR."""
    unrolled = _make_head(share_weights=False, num_offsets=3, use_elr=False)
    assert unrolled.stages is not None and len(unrolled.stages) == 3
    assert unrolled.shared_stage is None
    assert unrolled.offset_embed is None and unrolled.loop_embed is None
    assert unrolled.loop_conditioner is None
    assert unrolled.entry_modulation is None
    assert unrolled.adaptive_delta is None
    assert unrolled.loop_counts == [1, 1, 1]

    shared = _make_head(
        share_weights=True, num_offsets=4, num_layers_per_stage=2, use_elr=False
    )
    assert shared.stages is None and shared.shared_stage is not None
    assert len(shared.shared_stage.layers) == 2
    assert shared.loop_counts == [2, 3, 4, 5]
    assert shared.offset_embed is not None and shared.offset_embed.weight.shape == (4, 32)
    assert shared.loop_embed is not None and shared.loop_embed.weight.shape == (5, 32)
    assert torch.count_nonzero(shared.offset_embed.weight).item() == 0
    assert torch.count_nonzero(shared.loop_embed.weight).item() == 0
    assert shared.loop_conditioner is None
    assert shared.entry_modulation is None
    assert shared.adaptive_delta is None


@pytest.mark.parametrize("num_layers_per_stage", [1, 2, 3])
def test_num_layers_per_stage_supported(num_layers_per_stage: int) -> None:
    """num_layers_per_stage (1, 2, 3) builds exact layer counts in stages."""
    head = _make_head(
        share_weights=False, num_offsets=2, num_layers_per_stage=num_layers_per_stage
    )
    assert head.stages is not None
    assert all(len(stage.layers) == num_layers_per_stage for stage in head.stages)  # type: ignore[union-attr]


def test_init_validation_errors() -> None:
    """Rejects bad num_offsets, num_layers_per_stage, and loop_counts."""
    with pytest.raises(ValueError):
        _make_head(num_offsets=0)
    with pytest.raises(ValueError):
        _make_head(num_layers_per_stage=0)
    with pytest.raises(ValueError):
        _make_head(num_layers_per_stage=-1)
    with pytest.raises(ValueError):
        _make_head(num_layers_per_stage=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _make_head(num_offsets=3, loop_counts=[1, 1])
    with pytest.raises(ValueError):
        _make_head(num_offsets=2, loop_counts=[1, 0])
    with pytest.raises(ValueError):
        _make_head(num_offsets=2, loop_counts=[True, 2])


def test_forward_early_stop_on_short_sequence() -> None:
    """forward returns offsets 2..num_offsets+1, stopping early when shift >= seq_len."""
    head = _make_head(share_weights=False, num_offsets=5)
    hidden = torch.randn(2, 3, 32)
    embeds = torch.randn(2, 3, 32)
    out = head(hidden, embeds)
    assert sorted(out.keys()) == [2, 3]
    for tensor in out.values():
        assert tensor.shape == (2, 3, 32)


def test_exact_left_shift_causality() -> None:
    """Offset 2 ignores token_embeddings[:, 0] and position 0 ignores final token."""
    head = _make_head(share_weights=False, num_offsets=2)
    head.eval()
    hidden = torch.randn(2, 6, 32)
    embeds = torch.randn(2, 6, 32)
    base = head(hidden, embeds)[2]

    embeds_t0 = embeds.clone()
    embeds_t0[:, 0, :] += 10.0
    torch.testing.assert_close(head(hidden, embeds_t0)[2], base, atol=1e-6, rtol=1e-6)

    embeds_last = embeds.clone()
    embeds_last[:, -1, :] -= 10.0
    out_last = head(hidden, embeds_last)[2]
    torch.testing.assert_close(out_last[:, 0, :], base[:, 0, :], atol=1e-6, rtol=1e-6)


def test_shared_block_exact_recurrence_count() -> None:
    """share_weights=True with loop_counts=[2,3,4,5] calls apply_block 14 times."""
    head = _make_head(
        share_weights=True, num_offsets=4, num_layers_per_stage=2, loop_counts=[2, 3, 4, 5]
    )
    assert head.shared_stage is not None
    orig_apply = head.shared_stage.apply_block
    calls = 0

    def _spy(tokens: Tensor, cond: Tensor | None = None) -> Tensor:
        nonlocal calls
        calls += 1
        return orig_apply(tokens, cond=cond)

    head.shared_stage.apply_block = _spy  # type: ignore[method-assign]
    out = head(torch.randn(2, 8, 32), torch.randn(2, 8, 32))
    assert sorted(out.keys()) == [2, 3, 4, 5]
    assert calls == 14


def test_elr_looped_structure_recurrence_checkpointing_and_grads() -> None:
    """ELR looped mode wires ELR modules, calls apply_block 14x, checkpoints, and flows grads."""
    head = _make_head(
        share_weights=True,
        use_elr=True,
        num_layers_per_stage=2,
        num_offsets=4,
        loop_counts=[2, 3, 4, 5],
    )
    assert head.shared_stage is not None
    assert len(head.shared_stage.layers) == 2
    assert head.shared_stage.use_elr_cond is True
    assert head.loop_conditioner is not None
    assert head.entry_modulation is not None
    assert head.adaptive_delta is not None
    assert head.offset_embed is not None
    assert torch.count_nonzero(head.offset_embed.weight).item() == 0
    assert head.loop_embed is None

    # Spy apply_block call count.
    orig_apply = head.shared_stage.apply_block
    calls = 0

    def _spy(tokens: Tensor, cond: Tensor | None = None) -> Tensor:
        nonlocal calls
        calls += 1
        return orig_apply(tokens, cond=cond)

    head.shared_stage.apply_block = _spy  # type: ignore[method-assign]
    hidden_a = torch.randn(2, 8, 32, requires_grad=True)
    embed_a = torch.randn(2, 8, 32, requires_grad=True)
    out_a = head(hidden_a, embed_a)
    assert sorted(out_a.keys()) == [2, 3, 4, 5]
    assert calls == 14
    head.shared_stage.apply_block = orig_apply  # type: ignore[method-assign]

    # Step-0 backward gives p.grad is not None for ALL parameters.
    sum(v.sum() for v in out_a.values()).backward()
    for name, param in head.named_parameters():
        assert param.grad is not None, name
    grads_a = {k: p.grad.clone() for k, p in head.named_parameters() if p.grad is not None}

    # Gradient checkpointing parity.
    head.zero_grad()
    head.set_mtp_gradient_checkpointing(True)
    assert head.use_gradient_checkpointing is True
    hidden_b = hidden_a.detach().clone().requires_grad_(True)
    embed_b = embed_a.detach().clone().requires_grad_(True)
    out_b = head(hidden_b, embed_b)
    sum(v.sum() for v in out_b.values()).backward()
    for offset in out_a:
        torch.testing.assert_close(out_b[offset], out_a[offset], atol=1e-6, rtol=1e-6)
    for name, grad_a in grads_a.items():
        param = dict(head.named_parameters())[name]
        assert param.grad is not None
        torch.testing.assert_close(param.grad, grad_a, atol=1e-5, rtol=1e-5)

    # Once exit_gate is non-zero, entry_modulation receives non-zero grad.
    with torch.no_grad():
        head.adaptive_delta.exit_gate.weight.fill_(0.1)
    head.zero_grad()
    out_c = head(torch.randn(2, 8, 32), torch.randn(2, 8, 32))
    sum(v.sum() for v in out_c.values()).backward()
    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0.0
        for p in head.entry_modulation.parameters()
    )


def test_elr_chained_structure_and_grads() -> None:
    """ELR chained mode builds 5 stages, omits entry_modulation/embeds, and flows grads."""
    head = _make_head(
        share_weights=False,
        use_elr=True,
        num_layers_per_stage=1,
        num_offsets=5,
    )
    assert head.stages is not None and len(head.stages) == 5
    for stage in head.stages:
        assert len(stage.layers) == 1  # type: ignore[union-attr]
        assert stage.use_elr_cond is True  # type: ignore[union-attr]
    assert head.loop_conditioner is not None
    assert head.adaptive_delta is not None
    assert head.entry_modulation is None
    assert head.offset_embed is None
    assert head.loop_embed is None

    out = head(torch.randn(2, 8, 32), torch.randn(2, 8, 32))
    assert sorted(out.keys()) == [2, 3, 4, 5, 6]
    sum(v.sum() for v in out.values()).backward()

    for name, param in head.named_parameters():
        assert param.grad is not None, name
    for attr in ("w_beta", "gamma", "exit_gate"):
        obj = getattr(head.adaptive_delta, attr)
        params = [obj] if isinstance(obj, torch.nn.Parameter) else list(obj.parameters())
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in params), attr
    # At step 0, zero-init ELR heads keep d(out)/d(cond) == 0; once exit_gate != 0, grads flow.
    with torch.no_grad():
        head.adaptive_delta.exit_gate.weight.fill_(0.1)
    head.zero_grad()
    out_b = head(torch.randn(2, 8, 32), torch.randn(2, 8, 32))
    sum(v.sum() for v in out_b.values()).backward()
    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0.0
        for p in head.loop_conditioner.parameters()
    )


def test_mtp_gradient_checkpointing_parity() -> None:
    """set_mtp_gradient_checkpointing(True) toggles flag and matches forward/backward."""
    head = _make_head(share_weights=True, num_offsets=2, loop_counts=[2, 3])
    hidden_a = torch.randn(2, 6, 32, requires_grad=True)
    embed_a = torch.randn(2, 6, 32, requires_grad=True)
    out_a = head(hidden_a, embed_a)
    sum(v.sum() for v in out_a.values()).backward()
    grads_a = {k: p.grad.clone() for k, p in head.named_parameters() if p.grad is not None}

    head.zero_grad()
    head.set_mtp_gradient_checkpointing(True)
    assert head.use_gradient_checkpointing is True
    hidden_b = hidden_a.detach().clone().requires_grad_(True)
    embed_b = embed_a.detach().clone().requires_grad_(True)
    out_b = head(hidden_b, embed_b)
    sum(v.sum() for v in out_b.values()).backward()

    for offset in out_a:
        torch.testing.assert_close(out_b[offset], out_a[offset], atol=1e-6, rtol=1e-6)
    for name, grad_a in grads_a.items():
        param = dict(head.named_parameters())[name]
        assert param.grad is not None
        torch.testing.assert_close(param.grad, grad_a, atol=1e-5, rtol=1e-5)


def test_set_rope_and_forward_validation_errors() -> None:
    """set_rope shares exact RotaryEmbedding across all layers; forward validates shapes."""
    head = _make_head(share_weights=False, num_offsets=2, num_layers_per_stage=2)
    rope = RotaryEmbedding(head_dim=8, max_seq_len=64, base=10000.0)
    head.set_rope(rope)
    assert head.stages is not None
    for stage in head.stages:
        for layer in stage.layers:  # type: ignore[union-attr]
            assert layer.self_attn.rope is rope

    with pytest.raises(ValueError):
        head(torch.randn(6, 32), torch.randn(6, 32))
    with pytest.raises(ValueError):
        head(torch.randn(2, 6, 32), torch.randn(2, 5, 32))


def test_elr_looped_moe_head_offset_conditioner_checkpointing_and_aux_grads() -> None:
    """Spec 2.4: share_weights+offset_dim>0 uses OffsetConditioner; MoE+ckpt keeps aux/out grads."""
    from helion.nn.layers.looping.offset_conditioner import OffsetConditioner

    torch.manual_seed(53)
    head = DeepSeekMtpHead(
        model_dim=32,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_dim=64,
        num_offsets=3,
        num_layers_per_stage=2,
        share_weights=True,
        loop_counts=[2, 3, 4],
        max_seq_len=64,
        flash_attention="off",
        use_gradient_checkpointing=True,
        use_elr=True,
        d_cond=16,
        low_rank=8,
        offset_dim=16,
        offset_emb_dim=16,
        use_moe=True,
        num_routed_experts=4,
        num_shared_experts=1,
        top_k=2,
        expert_hidden_dim=16,
    )
    assert isinstance(head.offset_embed, OffsetConditioner)

    hidden = torch.randn(2, 8, 32, requires_grad=True)
    embeds = torch.randn(2, 8, 32, requires_grad=True)
    out = head(hidden, embeds)
    assert isinstance(out, dict)
    assert sorted(out.keys()) == [2, 3, 4]
    assert head.last_aux_loss is not None
    assert head.last_aux_loss.ndim == 0
    assert head.last_aux_loss.requires_grad
    assert len(head.last_expert_loads) == 2
    for load in head.last_expert_loads:
        assert load.shape == (4,)

    loss = sum(v.sum() for v in out.values()) + head.last_aux_loss
    loss.backward()
    assert hidden.grad is not None and hidden.grad.abs().sum().item() > 0.0
    assert embeds.grad is not None and embeds.grad.abs().sum().item() > 0.0
    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0.0
        for p in head.offset_embed.net.parameters()
    )
    assert head.adaptive_delta is not None
    assert head.adaptive_delta.exit_gate.weight.grad is not None
    assert head.adaptive_delta.exit_gate.weight.grad.abs().sum().item() > 0.0

    # After 1 optimizer step moves ELR gates off zero, cond_proj and loop_conditioner get grads.
    opt = torch.optim.SGD(head.parameters(), lr=0.1)
    opt.step()
    opt.zero_grad()
    out1 = head(hidden.detach(), embeds.detach())
    assert head.last_aux_loss is not None
    (sum(v.sum() for v in out1.values()) + head.last_aux_loss).backward()
    assert head.offset_embed.cond_proj.weight.grad is not None
    assert head.offset_embed.cond_proj.weight.grad.abs().sum().item() > 0.0
    assert head.loop_conditioner is not None
    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0.0
        for p in head.loop_conditioner.parameters()
    )


def test_offset_dim_zero_keeps_legacy_nn_embedding() -> None:
    """Spec 2.4: offset_dim=0 with share_weights=True preserves legacy nn.Embedding."""
    head = _make_head(share_weights=True, use_elr=True, num_offsets=3, loop_counts=[2, 3, 4])
    assert isinstance(head.offset_embed, torch.nn.Embedding)
    assert head.last_aux_loss is None
    assert head.last_expert_loads == []
