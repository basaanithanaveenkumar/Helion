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
    loop_counts: list[int] | None = None,
    use_gradient_checkpointing: bool = False,
) -> DeepSeekMtpHead:
    """Construct a small deterministic DeepSeekMtpHead for CPU unit tests."""
    torch.manual_seed(11)
    return DeepSeekMtpHead(
        model_dim=32,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_dim=64,
        num_offsets=num_offsets,
        share_weights=share_weights,
        loop_counts=loop_counts,
        max_seq_len=64,
        flash_attention="off",
        use_gradient_checkpointing=use_gradient_checkpointing,
    )


def test_registered_and_ports() -> None:
    """Req 2: DeepSeekMtpHead is registered under 'deepseek_mtp_head' with exact ports."""
    assert BLOCKS.get("deepseek_mtp_head") is DeepSeekMtpHead
    assert tuple(p.name for p in DeepSeekMtpHead.input_ports) == (
        "hidden_states",
        "token_embeddings",
    )
    assert tuple(p.name for p in DeepSeekMtpHead.output_ports) == ("mtp_hidden_states",)


def test_unrolled_and_shared_structure_defaults() -> None:
    """Req 2: Unrolled vs shared-block modes initialize stages, embeddings, and loop_counts."""
    unrolled = _make_head(share_weights=False, num_offsets=3)
    assert unrolled.stages is not None and len(unrolled.stages) == 3
    assert unrolled.shared_stage is None
    assert unrolled.offset_embed is None and unrolled.loop_embed is None
    assert unrolled.loop_counts == [1, 1, 1]

    shared = _make_head(share_weights=True, num_offsets=4)
    assert shared.stages is None and shared.shared_stage is not None
    assert shared.loop_counts == [2, 3, 4, 5]
    assert shared.offset_embed is not None and shared.offset_embed.weight.shape == (4, 32)
    assert shared.loop_embed is not None and shared.loop_embed.weight.shape == (5, 32)
    assert torch.count_nonzero(shared.offset_embed.weight).item() == 0
    assert torch.count_nonzero(shared.loop_embed.weight).item() == 0


def test_init_validation_errors() -> None:
    """Req 2: Rejects bad dims, num_offsets < 1, wrong loop_counts length, and bool/<=0 entries."""
    with pytest.raises(ValueError):
        _make_head(num_offsets=0)
    with pytest.raises(ValueError):
        _make_head(num_offsets=3, loop_counts=[1, 1])
    with pytest.raises(ValueError):
        _make_head(num_offsets=2, loop_counts=[1, 0])
    with pytest.raises(ValueError):
        _make_head(num_offsets=2, loop_counts=[True, 2])


def test_forward_early_stop_on_short_sequence() -> None:
    """Req 2: forward returns offsets 2..num_offsets+1, stopping early when shift >= seq_len."""
    head = _make_head(share_weights=False, num_offsets=5)
    hidden = torch.randn(2, 3, 32)
    embeds = torch.randn(2, 3, 32)
    out = head(hidden, embeds)
    assert sorted(out.keys()) == [2, 3]
    for tensor in out.values():
        assert tensor.shape == (2, 3, 32)


def test_exact_left_shift_causality() -> None:
    """Req 2: Offset 2 ignores token_embeddings[:, 0] and position 0 ignores final token."""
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
    """Req 2: share_weights=True with loop_counts=[2,3,4,5] calls apply_block 14 times."""
    head = _make_head(share_weights=True, num_offsets=4, loop_counts=[2, 3, 4, 5])
    assert head.shared_stage is not None
    orig_apply = head.shared_stage.apply_block
    calls = 0

    def _spy(tokens: Tensor) -> Tensor:
        nonlocal calls
        calls += 1
        return orig_apply(tokens)

    head.shared_stage.apply_block = _spy  # type: ignore[method-assign]
    out = head(torch.randn(2, 8, 32), torch.randn(2, 8, 32))
    assert sorted(out.keys()) == [2, 3, 4, 5]
    assert calls == 14


def test_mtp_gradient_checkpointing_parity() -> None:
    """Req 2: set_mtp_gradient_checkpointing(True) toggles flag and matches forward/backward."""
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
    """Req 2: set_rope shares exact RotaryEmbedding; forward rejects non-3D or mismatched shapes."""
    head = _make_head(share_weights=False, num_offsets=2)
    rope = RotaryEmbedding(head_dim=8, max_seq_len=64, base=10000.0)
    head.set_rope(rope)
    assert head.stages is not None
    for stage in head.stages:
        assert stage.self_attn.rope is rope  # type: ignore[union-attr]

    with pytest.raises(ValueError):
        head(torch.randn(6, 32), torch.randn(6, 32))
    with pytest.raises(ValueError):
        head(torch.randn(2, 6, 32), torch.randn(2, 5, 32))
