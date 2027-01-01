"""Unit tests for DeepSeekMtpStage (Section 10 blind spec verification)."""

import pytest
import torch
import torch.nn as nn

from helion.core.registry import BLOCKS
from helion.nn.blocks.heads.deepseek_mtp_layer import DeepSeekMtpLayer
from helion.nn.blocks.heads.deepseek_mtp_stage import DeepSeekMtpStage
from helion.nn.layers.looping.adaptive_delta_update import AdaptiveDeltaUpdate
from helion.nn.layers.looping.entry_modulation import EntryModulation
from helion.nn.layers.looping.loop_conditioner import LoopConditioner
from helion.nn.layers.positional.rotary_embedding import RotaryEmbedding


def _make_stage(
    model_dim: int = 32,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    num_layers: int = 1,
    use_elr_cond: bool = False,
    d_cond: int = 16,
    low_rank: int = 8,
) -> DeepSeekMtpStage:
    """Construct a small deterministic DeepSeekMtpStage for CPU unit tests."""
    torch.manual_seed(7)
    return DeepSeekMtpStage(
        model_dim=model_dim,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        ffn_hidden_dim=model_dim * 2,
        num_layers=num_layers,
        max_seq_len=64,
        flash_attention="off",
        use_elr_cond=use_elr_cond,
        d_cond=d_cond,
        low_rank=low_rank,
    )


def test_registered_in_blocks_and_ports() -> None:
    """DeepSeekMtpStage is registered under 'deepseek_mtp_stage' with exact ports."""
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
        ("num_layers", 0),
        ("num_layers", -1),
        ("num_layers", True),
        ("max_seq_len", 0),
        ("norm_eps", 0.0),
    ],
)
def test_init_rejects_invalid_dims_and_num_layers(bad_kwarg: str, bad_value: object) -> None:
    """__init__ validates core dimensions, norm_eps > 0, and num_layers >= 1 (non-bool)."""
    kwargs: dict[str, object] = {
        "model_dim": 32,
        "num_heads": 4,
        "num_kv_heads": 2,
        "ffn_hidden_dim": 64,
        "num_layers": 1,
        "max_seq_len": 64,
        "norm_eps": 1e-6,
    }
    kwargs[bad_kwarg] = bad_value
    with pytest.raises(ValueError):
        DeepSeekMtpStage(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("num_layers", [1, 2, 3])
def test_multi_layer_structure_set_rope_causality_and_grads(num_layers: int) -> None:
    """Stage builds num_layers DeepSeekMtpLayer modules, shares RoPE, is causal, flows grads."""
    stage = _make_stage(num_layers=num_layers)
    assert isinstance(stage.layers, nn.ModuleList)
    assert len(stage.layers) == num_layers
    assert all(isinstance(layer, DeepSeekMtpLayer) for layer in stage.layers)

    rope = RotaryEmbedding(head_dim=8, max_seq_len=64, base=10000.0)
    stage.set_rope(rope)
    for layer in stage.layers:
        assert layer.self_attn.rope is rope  # type: ignore[union-attr]

    stage.eval()
    prev_h = torch.randn(2, 8, 32)
    shifted = torch.randn(2, 8, 32)
    base_out = stage(prev_h, shifted, num_loops=2)
    assert base_out.shape == (2, 8, 32)

    prev_mod = prev_h.clone()
    prev_mod[:, -1, :] += 5.0
    torch.testing.assert_close(
        stage(prev_mod, shifted, num_loops=2)[:, :-1, :], base_out[:, :-1, :], atol=1e-6, rtol=1e-6
    )

    stage.train()
    prev_g = torch.randn(2, 6, 32, requires_grad=True)
    shift_g = torch.randn(2, 6, 32, requires_grad=True)
    stage(prev_g, shift_g, num_loops=1).sum().backward()
    assert prev_g.grad is not None and prev_g.grad.abs().sum().item() > 0.0
    assert shift_g.grad is not None and shift_g.grad.abs().sum().item() > 0.0
    for name in ("hidden_norm", "embed_norm", "proj", "out_norm"):
        grads = [p.grad for p in getattr(stage, name).parameters() if p.requires_grad]
        assert grads and all(g is not None and g.abs().sum().item() > 0.0 for g in grads), name
    for idx, layer in enumerate(stage.layers):
        grads = [p.grad for p in layer.parameters() if p.requires_grad]
        assert grads and all(g is not None and g.abs().sum().item() > 0.0 for g in grads), idx


def test_fuse_inputs_and_apply_block_shapes() -> None:
    """fuse_inputs projects 2D->D and apply_block preserves (B, T, D) shape."""
    stage = _make_stage(num_layers=2)
    prev_h = torch.randn(2, 6, 32)
    shifted = torch.randn(2, 6, 32)
    fused = stage.fuse_inputs(prev_h, shifted)
    assert fused.shape == (2, 6, 32)
    block_out = stage.apply_block(fused)
    assert block_out.shape == (2, 6, 32)


def test_loop_recurrence_matches_manual_two_passes() -> None:
    """num_loops=2 differs from 1 and matches manual 0.5*(state+base) recurrence."""
    stage = _make_stage(num_layers=1)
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
    expected = stage.out_norm(state)
    torch.testing.assert_close(out_2, expected, atol=1e-6, rtol=1e-6)


def test_elr_looped_mode_matches_manual_is_causal_and_flows_grads() -> None:
    """ELR looped mode matches manual recurrence, is causal, and flows gradients."""
    stage = _make_stage(num_layers=2, use_elr_cond=True, d_cond=16, low_rank=8)
    cond_net = LoopConditioner(d_cond=16, emb_dim=16, max_loops=4)
    entry_mod = EntryModulation(model_dim=32, d_cond=16, use_shift=True)
    delta_upd = AdaptiveDeltaUpdate(model_dim=32, d_cond=16)
    offset_vec = torch.randn(32)

    stage.eval()
    cond_net.eval()
    prev_h = torch.randn(2, 6, 32)
    shifted = torch.randn(2, 6, 32)

    out = stage(
        prev_h,
        shifted,
        num_loops=2,
        offset_vec=offset_vec,
        loop_conditioner=cond_net,
        entry_modulation=entry_mod,
        adaptive_delta=delta_upd,
    )

    base = stage.fuse_inputs(prev_h, shifted) + offset_vec
    state = base
    for loop_idx in (1, 2):
        c_i = cond_net(loop_idx, 2)
        s_tilde = state + base
        z_i = entry_mod(s_tilde, base, c_i, loop_idx=loop_idx)
        candidate = stage.apply_block(z_i, cond=c_i)
        state = delta_upd(state, candidate, s_tilde, c_i, loop_idx=loop_idx)
    expected = stage.out_norm(state)
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)

    # Strict causality check.
    prev_mod = prev_h.clone()
    prev_mod[:, -1, :] += 5.0
    out_mod = stage(
        prev_mod,
        shifted,
        num_loops=2,
        offset_vec=offset_vec,
        loop_conditioner=cond_net,
        entry_modulation=entry_mod,
        adaptive_delta=delta_upd,
    )
    torch.testing.assert_close(out_mod[:, :-1, :], out[:, :-1, :], atol=1e-6, rtol=1e-6)

    # Step-0 gradient flow: every ELR parameter receives a grad tensor.
    stage.train()
    cond_net.train()
    out_g = stage(
        prev_h,
        shifted,
        num_loops=2,
        offset_vec=offset_vec,
        loop_conditioner=cond_net,
        entry_modulation=entry_mod,
        adaptive_delta=delta_upd,
    )
    out_g.sum().backward()
    for mod in (cond_net, entry_mod, delta_upd):
        assert all(p.grad is not None for p in mod.parameters())

    # After exit_gate becomes non-zero (1 SGD step), entry_modulation gets non-zero grad.
    with torch.no_grad():
        delta_upd.exit_gate.weight.fill_(0.1)
    for mod in (stage, cond_net, entry_mod, delta_upd):
        mod.zero_grad()
    stage(
        prev_h,
        shifted,
        num_loops=2,
        offset_vec=offset_vec,
        loop_conditioner=cond_net,
        entry_modulation=entry_mod,
        adaptive_delta=delta_upd,
    ).sum().backward()
    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in entry_mod.parameters()
    )


def test_elr_chained_mode_matches_manual_and_flows_grads() -> None:
    """ELR chained mode (entry_modulation=None, num_loops=1) matches manual pass and flows grads."""
    stage = _make_stage(num_layers=1, use_elr_cond=True, d_cond=16, low_rank=8)
    cond_net = LoopConditioner(d_cond=16, emb_dim=16, max_loops=5)
    delta_upd = AdaptiveDeltaUpdate(model_dim=32, d_cond=16)

    stage.eval()
    cond_net.eval()
    prev_h = torch.randn(2, 6, 32)
    shifted = torch.randn(2, 6, 32)

    out = stage(
        prev_h,
        shifted,
        num_loops=1,
        loop_conditioner=cond_net,
        entry_modulation=None,
        adaptive_delta=delta_upd,
        stage_index=2,
        total_stages=5,
    )

    base = stage.fuse_inputs(prev_h, shifted)
    c_i = cond_net(3, 5)
    candidate = stage.apply_block(base, cond=c_i)
    state = delta_upd(base, candidate, base, c_i, loop_idx=1)
    expected = stage.out_norm(state)
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)

    stage.train()
    cond_net.train()
    stage(
        prev_h,
        shifted,
        num_loops=1,
        loop_conditioner=cond_net,
        entry_modulation=None,
        adaptive_delta=delta_upd,
        stage_index=2,
        total_stages=5,
    ).sum().backward()
    # At step 0, zero-init ELR heads keep d(out)/d(cond) == 0 while grads stay attached.
    assert all(p.grad is not None for p in cond_net.parameters())
    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in delta_upd.parameters()
    )
    layer0 = stage.layers[0]
    assert isinstance(layer0, DeepSeekMtpLayer)
    assert layer0.attn_cond is not None and layer0.ffn_cond is not None
    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0.0
        for p in layer0.attn_cond.parameters()
    )
    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0.0
        for p in layer0.ffn_cond.parameters()
    )
    # Once exit_gate moves off zero (post step 0), loop_conditioner receives non-zero gradients.
    with torch.no_grad():
        delta_upd.exit_gate.weight.fill_(0.1)
    cond_net.zero_grad()
    delta_upd.zero_grad()
    stage.zero_grad()
    stage(
        prev_h,
        shifted,
        num_loops=1,
        loop_conditioner=cond_net,
        entry_modulation=None,
        adaptive_delta=delta_upd,
        stage_index=2,
        total_stages=5,
    ).sum().backward()
    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in cond_net.parameters()
    )


def test_forward_validation_errors() -> None:
    """forward rejects bool/non-positive num_loops, non-3D tensors, and shape mismatch."""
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


def test_concat_offset_fusion_and_validation() -> None:
    """Spec 2.3: offset_dim > 0 builds proj(2D+offset_dim->D), concats [h,e,o], validates vec."""
    torch.manual_seed(41)
    stage = DeepSeekMtpStage(
        model_dim=32,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_dim=64,
        num_layers=1,
        max_seq_len=64,
        flash_attention="off",
        offset_dim=12,
    )
    assert stage.proj.in_features == 2 * 32 + 12

    prev_h = torch.randn(2, 6, 32)
    shifted = torch.randn(2, 6, 32)
    offset_vec = torch.randn(1, 1, 12)
    fused = stage.fuse_inputs(prev_h, shifted, offset_vec=offset_vec)
    assert fused.shape == (2, 6, 32)

    h_norm = stage.hidden_norm(prev_h)
    e_norm = stage.embed_norm(shifted)
    o_exp = offset_vec.expand(2, 6, 12)
    expected = stage.proj(torch.cat([h_norm, e_norm, o_exp], dim=-1))
    torch.testing.assert_close(fused, expected, atol=1e-6, rtol=1e-6)

    with pytest.raises(ValueError):
        stage.fuse_inputs(prev_h, shifted, offset_vec=None)
    with pytest.raises(ValueError):
        stage.fuse_inputs(prev_h, shifted, offset_vec=torch.randn(1, 1, 10))


@pytest.mark.parametrize("bad_offset_dim", [-1, True, False])
def test_stage_rejects_invalid_offset_dim(bad_offset_dim: object) -> None:
    """Spec 2.3: negative or bool offset_dim raises ValueError."""
    with pytest.raises(ValueError):
        DeepSeekMtpStage(
            model_dim=32,
            num_heads=4,
            num_kv_heads=2,
            ffn_hidden_dim=64,
            max_seq_len=64,
            flash_attention="off",
            offset_dim=bad_offset_dim,  # type: ignore[arg-type]
        )


def test_elr_offset_cond_and_moe_return_aux() -> None:
    """Spec 2.3: offset_cond shifts c_i in ELR; use_moe+return_aux returns (out, aux) & loads."""
    torch.manual_seed(43)
    stage = DeepSeekMtpStage(
        model_dim=32,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_dim=64,
        num_layers=2,
        max_seq_len=64,
        flash_attention="off",
        use_elr_cond=True,
        d_cond=16,
        low_rank=8,
        offset_dim=12,
        use_moe=True,
        num_routed_experts=4,
        num_shared_experts=1,
        top_k=2,
        expert_hidden_dim=16,
        moe_max_loops=3,
    )
    cond_net = LoopConditioner(d_cond=16, emb_dim=16, max_loops=3)
    entry_mod = EntryModulation(model_dim=32, d_cond=16, use_shift=True)
    delta_upd = AdaptiveDeltaUpdate(model_dim=32, d_cond=16)
    with torch.no_grad():
        delta_upd.exit_gate.weight.fill_(0.2)

    stage.eval()
    cond_net.eval()
    prev_h = torch.randn(2, 6, 32)
    shifted = torch.randn(2, 6, 32)
    offset_vec = torch.randn(1, 1, 12)
    zero_cond = torch.zeros(1, 1, 16)
    nonzero_cond = torch.ones(1, 1, 16) * 2.0

    out_zero, aux_zero = stage(
        prev_h,
        shifted,
        num_loops=2,
        offset_vec=offset_vec,
        loop_conditioner=cond_net,
        entry_modulation=entry_mod,
        adaptive_delta=delta_upd,
        offset_cond=zero_cond,
        return_aux=True,
    )
    out_nonzero, aux_nonzero = stage(
        prev_h,
        shifted,
        num_loops=2,
        offset_vec=offset_vec,
        loop_conditioner=cond_net,
        entry_modulation=entry_mod,
        adaptive_delta=delta_upd,
        offset_cond=nonzero_cond,
        return_aux=True,
    )
    assert out_zero.shape == (2, 6, 32)
    assert aux_zero.ndim == 0 and aux_nonzero.ndim == 0
    assert not torch.allclose(out_zero, out_nonzero)
    assert len(stage.last_expert_loads) == 2
    for load in stage.last_expert_loads:
        assert load.shape == (4,)

    plain_out = stage(
        prev_h,
        shifted,
        num_loops=2,
        offset_vec=offset_vec,
        loop_conditioner=cond_net,
        entry_modulation=entry_mod,
        adaptive_delta=delta_upd,
        offset_cond=zero_cond,
        return_aux=False,
    )
    assert isinstance(plain_out, torch.Tensor)
    torch.testing.assert_close(plain_out, out_zero, atol=1e-6, rtol=1e-6)


def test_stage_clears_layer_last_seq_aux_loss_while_aux_retains_grads() -> None:
    """Spec 2.10: stage clears layer.last_seq_aux_loss after forward; aux still backprops."""
    torch.manual_seed(47)
    stage = DeepSeekMtpStage(
        model_dim=32,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_dim=64,
        num_layers=2,
        max_seq_len=64,
        flash_attention="off",
        offset_dim=12,
        use_moe=True,
        num_routed_experts=4,
        num_shared_experts=1,
        top_k=2,
        expert_hidden_dim=16,
        moe_max_loops=2,
    )
    prev_h = torch.randn(2, 6, 32)
    shifted = torch.randn(2, 6, 32)
    offset_vec = torch.randn(1, 1, 12)

    out, aux = stage(prev_h, shifted, num_loops=2, offset_vec=offset_vec, return_aux=True)
    for layer in stage.layers:
        assert layer.last_seq_aux_loss is None  # type: ignore[union-attr]

    (out.sum() + aux).backward()
    for layer in stage.layers:
        ffn = layer.ffn  # type: ignore[union-attr]
        assert ffn.router.gate.weight.grad is not None
        assert ffn.router.gate.weight.grad.abs().sum().item() > 0.0
        assert any(
            p.grad is not None and p.grad.abs().sum().item() > 0.0
            for p in ffn.routed_experts.parameters()
        )
