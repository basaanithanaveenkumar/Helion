"""Unit tests for DeepSeekMtpLayer (Section 10 blind spec verification)."""

import pytest
import torch

from helion.core.registry import BLOCKS
from helion.nn.blocks.heads.deepseek_mtp_layer import DeepSeekMtpLayer
from helion.nn.layers.looping.loop_conditioned_sublayer import LoopConditionedSublayer
from helion.nn.layers.positional.rotary_embedding import RotaryEmbedding


def _make_layer(
    *,
    model_dim: int = 32,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    ffn_hidden_dim: int = 64,
    use_elr_cond: bool = False,
    d_cond: int = 16,
    low_rank: int = 8,
) -> DeepSeekMtpLayer:
    """Construct a small deterministic DeepSeekMtpLayer for CPU unit tests."""
    torch.manual_seed(5)
    return DeepSeekMtpLayer(
        model_dim=model_dim,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        ffn_hidden_dim=ffn_hidden_dim,
        max_seq_len=64,
        flash_attention="off",
        use_elr_cond=use_elr_cond,
        d_cond=d_cond,
        low_rank=low_rank,
    )


def test_registered_in_blocks_and_ports() -> None:
    """DeepSeekMtpLayer is registered under 'deepseek_mtp_layer' with exact ports."""
    assert BLOCKS.get("deepseek_mtp_layer") is DeepSeekMtpLayer
    assert tuple(p.name for p in DeepSeekMtpLayer.input_ports) == ("tokens", "cond")
    assert DeepSeekMtpLayer.input_ports[0].optional is False
    assert DeepSeekMtpLayer.input_ports[1].optional is True
    assert tuple(p.name for p in DeepSeekMtpLayer.output_ports) == ("output",)


@pytest.mark.parametrize(
    ("bad_kwarg", "bad_value", "use_elr_cond"),
    [
        ("model_dim", 0, False),
        ("num_heads", 0, False),
        ("num_kv_heads", -1, False),
        ("ffn_hidden_dim", 0, False),
        ("max_seq_len", 0, False),
        ("norm_eps", 0.0, False),
        ("d_cond", 0, True),
        ("low_rank", 0, True),
        ("d_cond", -4, True),
        ("low_rank", -2, True),
    ],
)
def test_init_rejects_non_positive_dims(
    bad_kwarg: str, bad_value: float, use_elr_cond: bool
) -> None:
    """__init__ validates core dimensions and ELR d_cond/low_rank > 0."""
    kwargs: dict[str, object] = {
        "model_dim": 32,
        "num_heads": 4,
        "num_kv_heads": 2,
        "ffn_hidden_dim": 64,
        "max_seq_len": 64,
        "norm_eps": 1e-6,
        "use_elr_cond": use_elr_cond,
        "d_cond": 16,
        "low_rank": 8,
    }
    kwargs[bad_kwarg] = bad_value
    with pytest.raises(ValueError):
        DeepSeekMtpLayer(**kwargs)  # type: ignore[arg-type]


def test_attributes_and_set_rope() -> None:
    """Attributes match standard vs ELR mode and set_rope updates self_attn.rope."""
    std = _make_layer(use_elr_cond=False)
    assert std.attn_norm is not None and std.self_attn is not None
    assert std.ffn_norm is not None and std.ffn is not None
    assert std.attn_cond is None and std.ffn_cond is None

    elr = _make_layer(use_elr_cond=True)
    assert isinstance(elr.attn_cond, LoopConditionedSublayer)
    assert isinstance(elr.ffn_cond, LoopConditionedSublayer)

    rope = RotaryEmbedding(head_dim=8, max_seq_len=64, base=10000.0)
    std.set_rope(rope)
    elr.set_rope(rope)
    assert std.self_attn.rope is rope
    assert elr.self_attn.rope is rope


def test_standard_mode_shape_causality_and_gradients() -> None:
    """Standard mode preserves (B, T, D), is strictly causal, and flows gradients everywhere."""
    layer = _make_layer(use_elr_cond=False)
    layer.eval()
    tokens = torch.randn(2, 8, 32)
    out = layer(tokens)
    assert out.shape == (2, 8, 32)

    tokens_mod = tokens.clone()
    tokens_mod[:, -1, :] += 5.0
    out_mod = layer(tokens_mod)
    torch.testing.assert_close(out_mod[:, :-1, :], out[:, :-1, :], atol=1e-6, rtol=1e-6)

    layer.train()
    x = torch.randn(2, 6, 32, requires_grad=True)
    layer(x).sum().backward()
    assert x.grad is not None and x.grad.abs().sum().item() > 0.0
    for name in ("attn_norm", "self_attn", "ffn_norm", "ffn"):
        submod = getattr(layer, name)
        grads = [p.grad for p in submod.parameters() if p.requires_grad]
        assert grads and all(g is not None and g.abs().sum().item() > 0.0 for g in grads), name


def test_elr_mode_requires_cond_matches_step0_standard_and_is_causal() -> None:
    """ELR mode requires cond, matches standard mode at step 0, and preserves causality."""
    std = _make_layer(use_elr_cond=False)
    elr = _make_layer(use_elr_cond=True, d_cond=16, low_rank=8)
    # Copy shared weights so both layers start from identical parameters.
    elr.attn_norm.load_state_dict(std.attn_norm.state_dict())
    elr.self_attn.load_state_dict(std.self_attn.state_dict())
    elr.ffn_norm.load_state_dict(std.ffn_norm.state_dict())
    elr.ffn.load_state_dict(std.ffn.state_dict())
    std.eval()
    elr.eval()

    tokens = torch.randn(2, 8, 32)
    cond = torch.randn(1, 1, 16)

    with pytest.raises(ValueError):
        elr(tokens, cond=None)

    std_out = std(tokens)
    elr_out = elr(tokens, cond=cond)
    assert elr_out.shape == (2, 8, 32)
    torch.testing.assert_close(elr_out, std_out, atol=1e-6, rtol=1e-6)

    tokens_mod = tokens.clone()
    tokens_mod[:, -1, :] -= 4.0
    elr_mod = elr(tokens_mod, cond=cond)
    torch.testing.assert_close(elr_mod[:, :-1, :], elr_out[:, :-1, :], atol=1e-6, rtol=1e-6)


def test_elr_mode_gradient_flow_to_conditioning_sublayers() -> None:
    """ELR mode propagates gradients to attn_cond and ffn_cond (and adapter once gate != 0)."""
    elr = _make_layer(use_elr_cond=True, d_cond=16, low_rank=8)
    assert elr.attn_cond is not None and elr.ffn_cond is not None

    tokens = torch.randn(2, 6, 32, requires_grad=True)
    cond = torch.randn(1, 1, 16, requires_grad=True)
    elr(tokens, cond=cond).sum().backward()

    assert tokens.grad is not None and tokens.grad.abs().sum().item() > 0.0
    assert cond.grad is not None
    for cond_mod in (elr.attn_cond, elr.ffn_cond):
        for name, param in cond_mod.named_parameters():
            assert param.grad is not None, name
        for head_name in ("scale", "shift", "out", "gate"):
            head_grad = getattr(cond_mod, head_name).weight.grad
            assert head_grad is not None and head_grad.abs().sum().item() > 0.0, head_name

    # Once gate is non-zero (e.g. after 1 optimizer step), down and up also get non-zero grads.
    with torch.no_grad():
        elr.attn_cond.gate.weight.fill_(0.1)
        elr.ffn_cond.gate.weight.fill_(0.1)
    elr.zero_grad()
    elr(torch.randn(2, 6, 32), cond=torch.randn(1, 1, 16)).sum().backward()
    for cond_mod in (elr.attn_cond, elr.ffn_cond):
        for adapter_name in ("down", "up"):
            grad = getattr(cond_mod, adapter_name).weight.grad
            assert grad is not None and grad.abs().sum().item() > 0.0, adapter_name
