"""Unit tests for DeepSeekMtpStage (Section 10 blind spec verification)."""

import pytest
import torch
import torch.nn as nn

from helion.core.registry import BLOCKS
from helion.nn.blocks.heads.deepseek_mtp_stage import DeepSeekMtpStage
from helion.nn.layers.positional.rotary_embedding import RotaryEmbedding


def _make_stage(model_dim: int = 32, num_heads: int = 4, num_kv_heads: int = 2) -> DeepSeekMtpStage:
    """Construct a small deterministic DeepSeekMtpStage for CPU unit tests."""
    torch.manual_seed(7)
    return DeepSeekMtpStage(
        model_dim=model_dim,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        ffn_hidden_dim=model_dim * 2,
        max_seq_len=64,
        flash_attention="off",
    )


def test_registered_in_blocks_and_ports() -> None:
    """Req 1: DeepSeekMtpStage is registered under 'deepseek_mtp_stage' with exact ports."""
    assert BLOCKS.get("deepseek_mtp_stage") is DeepSeekMtpStage
    assert tuple(p.name for p in DeepSeekMtpStage.input_ports) == ("prev_hidden", "shifted_embed")
    assert tuple(p.name for p in DeepSeekMtpStage.output_ports) == ("output",)


@pytest.mark.parametrize(
    ("bad_kwarg", "bad_value"),
    [
        ("model_dim", 0),
        ("num_heads", 0),
        ("num_kv_heads", -1),
        ("ffn_hidden_dim", 0),
        ("max_seq_len", 0),
        ("norm_eps", 0.0),
    ],
)
def test_init_rejects_non_positive_dims(bad_kwarg: str, bad_value: float) -> None:
    """Req 1: __init__ validates model_dim, heads, ffn_hidden_dim, max_seq_len, and norm_eps > 0."""
    kwargs: dict[str, object] = {
        "model_dim": 32,
        "num_heads": 4,
        "num_kv_heads": 2,
        "ffn_hidden_dim": 64,
        "max_seq_len": 64,
        "norm_eps": 1e-6,
    }
    kwargs[bad_kwarg] = bad_value
    with pytest.raises(ValueError):
        DeepSeekMtpStage(**kwargs)  # type: ignore[arg-type]


def test_set_rope_assigns_shared_instance() -> None:
    """Req 1: set_rope(rope) assigns the shared RotaryEmbedding instance to self.self_attn.rope."""
    stage = _make_stage(model_dim=32, num_heads=4, num_kv_heads=2)
    rope = RotaryEmbedding(head_dim=8, max_seq_len=64, base=10000.0)
    stage.set_rope(rope)
    assert stage.self_attn.rope is rope  # type: ignore[attr-defined]


def test_fuse_inputs_and_apply_block_shapes() -> None:
    """Req 1: fuse_inputs projects 2D->D and apply_block preserves (B, T, D) shape."""
    stage = _make_stage()
    prev_h = torch.randn(2, 6, 32)
    shifted = torch.randn(2, 6, 32)
    fused = stage.fuse_inputs(prev_h, shifted)
    assert fused.shape == (2, 6, 32)
    block_out = stage.apply_block(fused)
    assert block_out.shape == (2, 6, 32)


def test_forward_strict_causality() -> None:
    """Req 1: Mutating final token of prev_hidden or shifted_embed cannot affect earlier outputs."""
    stage = _make_stage()
    stage.eval()
    prev_h = torch.randn(2, 8, 32)
    shifted = torch.randn(2, 8, 32)
    base_out = stage(prev_h, shifted, num_loops=2)

    prev_mod = prev_h.clone()
    prev_mod[:, -1, :] += 5.0
    out_prev = stage(prev_mod, shifted, num_loops=2)
    torch.testing.assert_close(out_prev[:, :-1, :], base_out[:, :-1, :], atol=1e-6, rtol=1e-6)

    shifted_mod = shifted.clone()
    shifted_mod[:, -1, :] -= 5.0
    out_shift = stage(prev_h, shifted_mod, num_loops=2)
    torch.testing.assert_close(out_shift[:, :-1, :], base_out[:, :-1, :], atol=1e-6, rtol=1e-6)


def test_loop_recurrence_matches_manual_two_passes() -> None:
    """Req 1: num_loops=2 differs from 1 and matches manual 0.5*(state+base) recurrence."""
    stage = _make_stage()
    stage.eval()
    prev_h = torch.randn(2, 6, 32)
    shifted = torch.randn(2, 6, 32)
    offset_vec = torch.randn(32)
    loop_embed = nn.Embedding(3, 32)

    out_1 = stage(prev_h, shifted, num_loops=1, loop_embed=loop_embed, offset_vec=offset_vec)
    out_2 = stage(prev_h, shifted, num_loops=2, loop_embed=loop_embed, offset_vec=offset_vec)
    assert not torch.allclose(out_1, out_2)

    base = stage.fuse_inputs(prev_h, shifted) + offset_vec
    state = stage.apply_block(base + loop_embed.weight[0])
    state = stage.apply_block(0.5 * (state + base) + loop_embed.weight[1])
    expected = stage.out_norm(state)  # type: ignore[operator]
    torch.testing.assert_close(out_2, expected, atol=1e-6, rtol=1e-6)


def test_forward_validation_errors() -> None:
    """Req 1: forward rejects bool/non-positive num_loops, non-3D tensors, and shape mismatch."""
    stage = _make_stage()
    a = torch.randn(2, 6, 32)
    b = torch.randn(2, 6, 32)
    with pytest.raises(ValueError):
        stage(a, b, num_loops=0)
    with pytest.raises(ValueError):
        stage(a, b, num_loops=True)
    with pytest.raises(ValueError):
        stage(a, torch.randn(2, 5, 32))
    with pytest.raises(ValueError):
        stage(torch.randn(6, 32), torch.randn(6, 32))


def test_gradient_flow_to_all_submodules_and_inputs() -> None:
    """Req 1: Gradients flow to hidden_norm, embed_norm, proj, self_attn, ffn, out_norm, inputs."""
    stage = _make_stage()
    prev_h = torch.randn(2, 6, 32, requires_grad=True)
    shifted = torch.randn(2, 6, 32, requires_grad=True)
    out = stage(prev_h, shifted, num_loops=2)
    out.sum().backward()

    assert prev_h.grad is not None and prev_h.grad.abs().sum().item() > 0.0
    assert shifted.grad is not None and shifted.grad.abs().sum().item() > 0.0
    for name in ("hidden_norm", "embed_norm", "proj", "self_attn", "ffn", "out_norm"):
        submod = getattr(stage, name)
        grads = [p.grad for p in submod.parameters() if p.requires_grad]
        assert grads and all(g is not None and g.abs().sum().item() > 0.0 for g in grads), name
