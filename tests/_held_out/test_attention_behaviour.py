"""Held-out independent behaviour tests for Helion attention layers."""

import io
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from helion.core.builder import load_layer_from_yaml
from helion.nn.layers.attention import (
    GroupedQueryAttention,
    MultiHeadLatentAttention,
    SlidingWindowAttention,
)
from helion.nn.layers.positional import RotaryEmbedding

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs" / "layers"


def _sync_weights(src: nn.Module, dst: nn.Module) -> None:
    """Synchronize weights from src to dst for cross-layer equivalence checks."""
    src_sd = src.state_dict()
    dst_sd = dst.state_dict()
    if src_sd.keys() == dst_sd.keys():
        dst.load_state_dict(src_sd)
        return
    assert len(src_sd) == len(dst_sd)
    dst.load_state_dict(dict(zip(dst_sd.keys(), src_sd.values(), strict=True)))


def test_held_out_hand_worked_rope_exact_values_and_norm() -> None:
    """Spec §5 (RotaryEmbedding): hand-worked 2D rotation values and exact L2 norm."""
    # With head_dim=2 and base=10.0, inv_freq = [1 / 10^0] = [1.0], so angle(p) = p radians.
    rope = RotaryEmbedding(head_dim=2, max_seq_len=8, base=10.0)
    vec = torch.tensor([[[[3.0, 4.0], [3.0, 4.0], [3.0, 4.0]]]], dtype=torch.float32)

    out = rope(vec, position_offset=0)
    expected = torch.tensor(
        [
            [
                [
                    [3.0, 4.0],
                    [
                        3.0 * math.cos(1.0) - 4.0 * math.sin(1.0),
                        4.0 * math.cos(1.0) + 3.0 * math.sin(1.0),
                    ],
                    [
                        3.0 * math.cos(2.0) - 4.0 * math.sin(2.0),
                        4.0 * math.cos(2.0) + 3.0 * math.sin(2.0),
                    ],
                ]
            ]
        ],
        dtype=torch.float32,
    )
    # Closed-form 2D rotation matches within fp32 trig accuracy (~1e-6).
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)
    norms = torch.linalg.vector_norm(out, dim=-1)
    torch.testing.assert_close(norms, torch.full_like(norms, 5.0), atol=1e-5, rtol=1e-5)


def test_held_out_gqa_scaled_dot_product_and_bf16_softmax_upcast() -> None:
    """Spec §5 (Shared Attention & GQA): 1/sqrt(d) scaling and fp32 softmax cast back."""
    torch.manual_seed(901)
    gqa = GroupedQueryAttention(
        model_dim=24,
        num_heads=4,
        num_kv_heads=2,
        is_causal=True,
    )
    gqa.eval()

    tokens = torch.randn(2, 5, 24)
    res = gqa(tokens)

    query = res["query"]
    key = res["key"]
    if key.shape[1] == 2:
        key = key.repeat_interleave(2, dim=1)

    scores = (query @ key.transpose(-2, -1)) / math.sqrt(6.0)
    causal = torch.triu(torch.ones(5, 5, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal, float("-inf"))
    expected_weights = torch.softmax(scores.float(), dim=-1).to(query.dtype)

    # Returned weights must match explicit 1/sqrt(head_dim) causal softmax (~1e-6).
    torch.testing.assert_close(res["weights"], expected_weights, atol=1e-6, rtol=1e-6)

    # Verify bfloat16 execution casts float32 softmax back to query.dtype (bfloat16).
    gqa_bf16 = gqa.to(torch.bfloat16)
    res_bf16 = gqa_bf16(tokens.to(torch.bfloat16))
    assert res_bf16["weights"].dtype == torch.bfloat16
    assert res_bf16["output"].dtype == torch.bfloat16
    # Float32 softmax cast to bf16 sums to 1.0 within bf16 mantissa tolerance (~1e-2).
    torch.testing.assert_close(
        res_bf16["weights"].float().sum(dim=-1),
        torch.ones(2, 4, 5),
        atol=1e-2,
        rtol=1e-2,
    )


def test_held_out_causal_jacobian_has_zero_future_leakage_all_layers() -> None:
    """Spec §5 (Shared Attention): causal layers have zero future perturbation or gradient."""
    torch.manual_seed(902)
    seq_len = 6
    layers: list[nn.Module] = [
        GroupedQueryAttention(model_dim=16, num_heads=4, num_kv_heads=2, is_causal=True),
        MultiHeadLatentAttention(
            model_dim=16,
            num_heads=4,
            kv_lora_rank=6,
            qk_nope_head_dim=4,
            qk_rope_head_dim=2,
            v_head_dim=4,
            q_lora_rank=8,
            is_causal=True,
        ),
        SlidingWindowAttention(
            model_dim=16,
            num_heads=4,
            num_kv_heads=2,
            window_size=3,
            is_causal=True,
        ),
    ]
    base_tokens = torch.randn(2, seq_len, 16)

    for layer in layers:
        layer.eval()
        ref_out = layer(base_tokens)["output"]

        for query_pos in range(seq_len - 1):
            # Future perturbation check.
            perturbed = base_tokens.clone()
            perturbed[:, query_pos + 1 :, :] += 1000.0
            pert_out = layer(perturbed)["output"]
            torch.testing.assert_close(
                pert_out[:, : query_pos + 1, :],
                ref_out[:, : query_pos + 1, :],
                atol=1e-6,
                rtol=1e-6,
            )

            # Future gradient check.
            probe = base_tokens.clone().requires_grad_(True)
            out_dict = layer(probe)
            (out_dict["output"][:, query_pos, :] ** 2).sum().backward()
            assert probe.grad is not None
            assert torch.count_nonzero(probe.grad[:, query_pos + 1 :, :]).item() == 0


def test_held_out_sliding_window_bidirectional_banded_leakage_audit() -> None:
    """Spec §5 (SWA): non-causal window |i - j| < w has zero out-of-band leakage everywhere."""
    torch.manual_seed(903)
    seq_len = 7
    window = 2
    swa = SlidingWindowAttention(
        model_dim=16,
        num_heads=4,
        num_kv_heads=2,
        window_size=window,
        is_causal=False,
    )
    swa.eval()
    base = torch.randn(2, seq_len, 16)
    base_out = swa(base)["output"]

    for i in range(seq_len):
        outside = [j for j in range(seq_len) if abs(i - j) >= window]
        inside = [j for j in range(seq_len) if abs(i - j) < window]

        perturbed = base.clone()
        perturbed[:, outside, :] += 5000.0
        pert_out = swa(perturbed)["output"]
        # Out-of-window spikes cannot perturb position i (fp32 ~1e-6).
        torch.testing.assert_close(pert_out[:, i, :], base_out[:, i, :], atol=1e-6, rtol=1e-6)

        probe = base.clone().requires_grad_(True)
        (swa(probe)["output"][:, i, :] ** 2).sum().backward()
        assert probe.grad is not None
        assert torch.count_nonzero(probe.grad[:, outside, :]).item() == 0
        assert probe.grad[:, inside, :].abs().sum().item() > 0.0


@pytest.mark.parametrize("is_causal", [True, False])
def test_held_out_gqa_swa_forward_and_backward_equivalence(is_causal: bool) -> None:
    """Spec §5 (SWA & GQA): identical forward outputs and backward gradients when w >= T."""
    seq_len = 5
    torch.manual_seed(904)
    gqa = GroupedQueryAttention(
        model_dim=16,
        num_heads=4,
        num_kv_heads=2,
        is_causal=is_causal,
        use_bias=True,
    )
    torch.manual_seed(904)
    swa = SlidingWindowAttention(
        model_dim=16,
        num_heads=4,
        num_kv_heads=2,
        window_size=seq_len,
        is_causal=is_causal,
        use_bias=True,
    )
    _sync_weights(gqa, swa)
    gqa.eval()
    swa.eval()

    add_mask = torch.zeros(2, 1, seq_len, seq_len)
    add_mask[:, :, :, -1] = -1.25

    x_gqa = torch.randn(2, seq_len, 16, requires_grad=True)
    x_swa = x_gqa.detach().clone().requires_grad_(True)

    res_gqa = gqa(x_gqa, attention_mask=add_mask)
    res_swa = swa(x_swa, attention_mask=add_mask)

    torch.testing.assert_close(res_swa["weights"], res_gqa["weights"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(res_swa["output"], res_gqa["output"], atol=1e-6, rtol=1e-6)

    grad_target = torch.randn_like(res_gqa["output"])
    (res_gqa["output"] * grad_target).sum().backward()
    (res_swa["output"] * grad_target).sum().backward()

    assert x_gqa.grad is not None and x_swa.grad is not None
    torch.testing.assert_close(x_swa.grad, x_gqa.grad, atol=1e-6, rtol=1e-6)
    for p_gqa, p_swa in zip(gqa.parameters(), swa.parameters(), strict=True):
        assert p_gqa.grad is not None and p_swa.grad is not None
        torch.testing.assert_close(p_swa.grad, p_gqa.grad, atol=1e-6, rtol=1e-6)


def test_held_out_mla_latent_compression_scale_and_rope_norm_preservation() -> None:
    """Spec §5 (MLA): latent compression, 1/sqrt(d_nope+d_rope) scale, and RoPE norm invariance."""
    torch.manual_seed(905)
    nope_dim = 6
    rope_dim = 4
    mla = MultiHeadLatentAttention(
        model_dim=32,
        num_heads=4,
        kv_lora_rank=10,
        qk_nope_head_dim=nope_dim,
        qk_rope_head_dim=rope_dim,
        v_head_dim=8,
        q_lora_rank=14,
        is_causal=False,
    )
    mla.eval()

    tokens = torch.randn(2, 6, 32)
    res = mla(tokens)

    # Latent KV tensor compresses uncompressed multi-head K + V elements.
    assert res["kv_latent"].numel() < (res["key"].numel() + res["value"].numel())

    # Pointwise locality of kv_latent: changing token 5 does not alter kv_latent at 0..4.
    tokens_mod = tokens.clone()
    tokens_mod[:, 5, :] += 42.0
    res_mod = mla(tokens_mod)
    torch.testing.assert_close(
        res_mod["kv_latent"][:, :5, :],
        res["kv_latent"][:, :5, :],
        atol=1e-6,
        rtol=1e-6,
    )

    # Verify exact MLA score scale 1 / sqrt(qk_nope_head_dim + qk_rope_head_dim).
    scale = 1.0 / math.sqrt(float(nope_dim + rope_dim))
    manual_scores = (res["query"] @ res["key"].transpose(-2, -1)) * scale
    manual_weights = torch.softmax(manual_scores.float(), dim=-1).to(tokens.dtype)
    torch.testing.assert_close(res["weights"], manual_weights, atol=1e-6, rtol=1e-6)

    # Constant input across time gives constant L2 norm on decoupled q_rope and k_rope (~1e-5).
    const_tokens = tokens[:, :1, :].expand(2, 6, 32).clone()
    res_const = mla(const_tokens)
    q_rope_norm = torch.linalg.vector_norm(res_const["query"][..., nope_dim:], dim=-1)
    k_rope_norm = torch.linalg.vector_norm(res_const["key"][..., nope_dim:], dim=-1)
    for pos in range(1, 6):
        torch.testing.assert_close(
            q_rope_norm[:, :, pos],
            q_rope_norm[:, :, 0],
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            k_rope_norm[:, :, pos],
            k_rope_norm[:, :, 0],
            atol=1e-5,
            rtol=1e-5,
        )


def test_held_out_serialized_checkpoint_round_trip_from_yaml_configs() -> None:
    """Spec §4 & §5: all YAML-built layers survive serialized state_dict checkpoint reload."""
    torch.manual_seed(906)

    yaml_and_inputs = [
        ("rotary_embedding.yaml", torch.randn(2, 4, 6, 32)),
        ("grouped_query_attention.yaml", torch.randn(2, 6, 128)),
        ("multi_head_latent_attention.yaml", torch.randn(2, 6, 128)),
        ("sliding_window_attention.yaml", torch.randn(2, 6, 128)),
    ]

    for filename, sample_input in yaml_and_inputs:
        yaml_path = CONFIGS_DIR / filename
        original = load_layer_from_yaml(yaml_path)
        original.eval()

        buffer = io.BytesIO()
        torch.save(original.state_dict(), buffer)
        buffer.seek(0)

        reloaded = load_layer_from_yaml(yaml_path)
        reloaded.load_state_dict(torch.load(buffer, weights_only=True))
        reloaded.eval()

        out_orig = original(sample_input)
        out_reload = reloaded(sample_input)
        if isinstance(out_orig, torch.Tensor):
            torch.testing.assert_close(out_reload, out_orig, atol=1e-6, rtol=1e-6)
        else:
            for key, tensor in out_orig.items():
                torch.testing.assert_close(out_reload[key], tensor, atol=1e-6, rtol=1e-6)
