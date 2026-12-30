"""Unit tests for Helion's GroupedQueryAttention layer."""

import pytest
import torch

from helion.nn.layers.attention import GroupedQueryAttention


def test_output_dict_keys_and_shapes() -> None:
    """Spec §5 (GroupedQueryAttention): returns output, weights, query, key, value with shapes."""
    torch.manual_seed(101)
    layer = GroupedQueryAttention(model_dim=32, num_heads=4, num_kv_heads=2, is_causal=True)
    tokens = torch.randn(2, 6, 32)

    result = layer(tokens)
    assert {"output", "weights", "query", "key", "value"}.issubset(result.keys())
    assert result["output"].shape == (2, 6, 32)
    assert result["weights"].shape == (2, 4, 6, 6)
    assert result["query"].shape == (2, 4, 6, 8)
    assert result["key"].ndim == 4
    assert result["key"].shape[0] == 2
    assert result["key"].shape[1] in (2, 4)
    assert result["key"].shape[2:] == (6, 8)
    assert result["value"].shape == result["key"].shape

    # Post-softmax probabilities are non-negative and sum to 1 along key dim (fp32 ~1e-6).
    assert (result["weights"] >= 0.0).all()
    torch.testing.assert_close(
        result["weights"].sum(dim=-1),
        torch.ones(2, 4, 6),
        atol=1e-6,
        rtol=1e-6,
    )


@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("num_kv_heads", [4, 2, 1])
def test_mha_gqa_and_mqa_modes_and_parameter_counts(
    num_kv_heads: int,
    use_bias: bool,
) -> None:
    """Spec §5 (GroupedQueryAttention): supports MHA (H_kv==H), GQA, and MQA (H_kv==1)."""
    torch.manual_seed(102)
    model_dim = 24
    num_heads = 4
    head_dim = model_dim // num_heads

    layer = GroupedQueryAttention(
        model_dim=model_dim,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        use_bias=use_bias,
    )
    kv_dim = num_kv_heads * head_dim
    expected_params = 2 * model_dim * model_dim + 2 * model_dim * kv_dim
    if use_bias:
        expected_params += 2 * model_dim + 2 * kv_dim

    actual_params = sum(param.numel() for param in layer.parameters())
    assert actual_params == expected_params

    out = layer(torch.randn(2, 5, model_dim))
    assert out["output"].shape == (2, 5, model_dim)
    assert out["weights"].shape == (2, num_heads, 5, 5)


def test_causal_masking_blocks_future_positions() -> None:
    """Spec §5 (Shared Attention & GQA): is_causal=True prevents attending to future tokens."""
    torch.manual_seed(103)
    causal = GroupedQueryAttention(model_dim=16, num_heads=4, num_kv_heads=2, is_causal=True)
    causal.eval()

    tokens_a = torch.randn(2, 6, 16)
    tokens_b = tokens_a.clone()
    tokens_b[:, 3:, :] += 50.0  # Perturb future positions t >= 3.

    out_a = causal(tokens_a)
    out_b = causal(tokens_b)

    upper = torch.triu(out_a["weights"], diagonal=1)
    assert torch.count_nonzero(upper).item() == 0
    # Positions 0..2 cannot depend on tokens at 3..5 (fp32 exact / 1e-6).
    torch.testing.assert_close(
        out_a["output"][:, :3, :],
        out_b["output"][:, :3, :],
        atol=1e-6,
        rtol=1e-6,
    )

    tokens_grad = tokens_a.clone().requires_grad_(True)
    causal(tokens_grad)["output"][:, 2, :].sum().backward()
    assert tokens_grad.grad is not None
    assert torch.count_nonzero(tokens_grad.grad[:, 3:, :]).item() == 0

    non_causal = GroupedQueryAttention(model_dim=16, num_heads=4, num_kv_heads=2, is_causal=False)
    nc_weights = non_causal(tokens_a)["weights"]
    assert torch.count_nonzero(torch.triu(nc_weights, diagonal=1)).item() > 0


def test_boolean_attention_masks_all_supported_shapes() -> None:
    """Spec §5 (Shared Attention): supports all 5 boolean attention_mask shapes."""
    torch.manual_seed(104)
    batch, heads, seq_len, dim = 2, 4, 5, 16
    layer = GroupedQueryAttention(model_dim=dim, num_heads=heads, num_kv_heads=2, is_causal=False)
    layer.eval()
    tokens = torch.randn(batch, seq_len, dim)

    # Mask out key positions 3 and 4 across all queries and batch items.
    key_keep = torch.tensor([True, True, True, False, False])
    mask_bt = key_keep.unsqueeze(0).expand(batch, seq_len).clone()
    mask_tt = key_keep.unsqueeze(0).expand(seq_len, seq_len).clone()
    mask_b11t = key_keep.view(1, 1, 1, seq_len).expand(batch, 1, 1, seq_len).clone()
    mask_b1tt = key_keep.view(1, 1, 1, seq_len).expand(batch, 1, seq_len, seq_len).clone()
    mask_bhtt = key_keep.view(1, 1, 1, seq_len).expand(batch, heads, seq_len, seq_len).clone()

    ref = layer(tokens, attention_mask=mask_bt)
    assert torch.count_nonzero(ref["weights"][..., 3:]).item() == 0

    for mask in (mask_tt, mask_b11t, mask_b1tt, mask_bhtt):
        res = layer(tokens, attention_mask=mask)
        # Equivalent boolean mask shapes must produce identical outputs within fp32 tolerance.
        torch.testing.assert_close(res["weights"], ref["weights"], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(res["output"], ref["output"], atol=1e-6, rtol=1e-6)


def test_additive_attention_masks_all_supported_shapes() -> None:
    """Spec §5 (Shared Attention): supports all 4 additive float attention_mask shapes."""
    torch.manual_seed(105)
    batch, heads, seq_len, dim = 2, 4, 5, 16
    layer = GroupedQueryAttention(model_dim=dim, num_heads=heads, num_kv_heads=2, is_causal=False)
    layer.eval()
    tokens = torch.randn(batch, seq_len, dim)

    unmasked = layer(tokens)
    for zero_shape in (
        (seq_len, seq_len),
        (1, 1, seq_len, seq_len),
        (batch, 1, seq_len, seq_len),
        (batch, heads, seq_len, seq_len),
    ):
        zero_res = layer(tokens, attention_mask=torch.zeros(zero_shape))
        # Zero additive bias leaves softmax scores unchanged (fp32 ~1e-6).
        torch.testing.assert_close(zero_res["output"], unmasked["output"], atol=1e-6, rtol=1e-6)

    bool_mask = torch.tensor([[True, True, False, True, False]]).expand(batch, seq_len)
    add_mask = torch.where(
        bool_mask.view(batch, 1, 1, seq_len).expand(batch, 1, seq_len, seq_len),
        0.0,
        float("-inf"),
    )
    res_bool = layer(tokens, attention_mask=bool_mask)
    res_add = layer(tokens, attention_mask=add_mask)
    torch.testing.assert_close(res_add["weights"], res_bool["weights"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(res_add["output"], res_bool["output"], atol=1e-6, rtol=1e-6)


def test_fully_masked_row_yields_zero_without_nan() -> None:
    """Spec §5 (Shared Attention): fully masked rows produce 0.0 weights and no NaN values."""
    torch.manual_seed(106)
    layer = GroupedQueryAttention(
        model_dim=16,
        num_heads=4,
        num_kv_heads=2,
        is_causal=True,
        use_bias=False,
    )
    tokens = torch.randn(2, 4, 16, requires_grad=True)

    all_false = torch.zeros(2, 4, dtype=torch.bool)
    out = layer(tokens, attention_mask=all_false)

    assert not torch.isnan(out["weights"]).any()
    assert not torch.isnan(out["output"]).any()
    assert torch.count_nonzero(out["weights"]).item() == 0
    assert torch.count_nonzero(out["output"]).item() == 0

    # Also test partial row fully masked via additive -inf on row 1 only.
    partial_add = torch.zeros(2, 1, 4, 4)
    partial_add[0, 0, 1, :] = float("-inf")
    out_partial = layer(tokens, attention_mask=partial_add)
    assert not torch.isnan(out_partial["weights"]).any()
    assert not torch.isnan(out_partial["output"]).any()
    assert torch.count_nonzero(out_partial["weights"][0, :, 1, :]).item() == 0


def test_single_token_and_pre_dropout_weights_contract() -> None:
    """Spec §5 (Shared Attention): handles T=1 and returns pre-dropout weights summing to 1."""
    torch.manual_seed(107)
    layer = GroupedQueryAttention(
        model_dim=16,
        num_heads=4,
        num_kv_heads=2,
        dropout=0.5,
        is_causal=True,
    )
    layer.train()

    single = layer(torch.randn(2, 1, 16))
    assert single["output"].shape == (2, 1, 16)
    torch.testing.assert_close(
        single["weights"],
        torch.ones(2, 4, 1, 1),
        atol=1e-6,
        rtol=1e-6,
    )

    multi = layer(torch.randn(2, 6, 16))
    # Returned weights must be post-softmax BEFORE dropout, so every row sums to 1.0 (~1e-6).
    torch.testing.assert_close(
        multi["weights"].sum(dim=-1),
        torch.ones(2, 4, 6),
        atol=1e-6,
        rtol=1e-6,
    )


def test_gradient_flow_determinism_and_state_dict_round_trip() -> None:
    """Spec §5 (GroupedQueryAttention): gradients reach all params and state_dict round-trips."""
    torch.manual_seed(108)
    layer = GroupedQueryAttention(
        model_dim=16,
        num_heads=4,
        num_kv_heads=2,
        is_causal=True,
        use_bias=True,
    )
    layer.eval()
    tokens = torch.randn(2, 5, 16, requires_grad=True)

    out_1 = layer(tokens)
    out_2 = layer(tokens.detach())
    assert torch.equal(out_1["output"].detach(), out_2["output"])

    out_1["output"].pow(2).mean().backward()
    assert tokens.grad is not None
    assert torch.isfinite(tokens.grad).all()
    assert tokens.grad.abs().sum().item() > 0.0
    for name, param in layer.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all()

    restored = GroupedQueryAttention(
        model_dim=16,
        num_heads=4,
        num_kv_heads=2,
        is_causal=True,
        use_bias=True,
    )
    restored.load_state_dict(layer.state_dict())
    restored.eval()
    out_restored = restored(tokens.detach())
    torch.testing.assert_close(out_restored["output"], out_2["output"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_restored["weights"], out_2["weights"], atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    ("model_dim", "num_heads", "num_kv_heads", "dropout"),
    [
        (0, 4, 2, 0.0),
        (-16, 4, 2, 0.0),
        (16, 0, 2, 0.0),
        (16, -4, 2, 0.0),
        (16, 4, 0, 0.0),
        (16, 4, -2, 0.0),
        (18, 4, 2, 0.0),  # model_dim not divisible by num_heads
        (16, 4, 3, 0.0),  # num_heads not divisible by num_kv_heads
        (16, 4, 2, -0.1),
        (16, 4, 2, 1.0),
        (16, 4, 2, 1.5),
    ],
)
def test_invalid_config_and_inputs_raise_value_error(
    model_dim: int,
    num_heads: int,
    num_kv_heads: int,
    dropout: float,
) -> None:
    """Spec §5 (Shared Attention & GQA): invalid settings or tensor shapes raise ValueError."""
    with pytest.raises(ValueError):
        GroupedQueryAttention(
            model_dim=model_dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            dropout=dropout,
        )

    valid = GroupedQueryAttention(model_dim=16, num_heads=4, num_kv_heads=2)
    with pytest.raises(ValueError):
        valid(torch.randn(5, 16))  # 2D tokens
    with pytest.raises(ValueError):
        valid(torch.randn(2, 1, 5, 16))  # 4D tokens
    with pytest.raises(ValueError):
        valid(torch.randn(2, 5, 12))  # model_dim mismatch
    with pytest.raises(ValueError):
        valid(torch.randn(2, 5, 16), attention_mask=torch.ones(5, dtype=torch.bool))  # 1D mask
    with pytest.raises(ValueError):
        valid(torch.randn(2, 5, 16), attention_mask=torch.ones(2, 6, dtype=torch.bool))  # bad T
    with pytest.raises(ValueError):
        valid(torch.randn(2, 5, 16), attention_mask=torch.zeros(2, 5))  # (B, T) float disallowed
    with pytest.raises(ValueError):
        valid(torch.randn(2, 5, 16), attention_mask=torch.zeros(2, 3, 5, 5))  # bad head count


def test_gqa_fused_vs_unfused_forward_backward_and_param_parity() -> None:
    """Fused QKV GQA matches unfused forward, backward, and parameter count with QK-Norm + RoPE."""
    torch.manual_seed(109)
    kwargs = {
        "model_dim": 32,
        "num_heads": 4,
        "num_kv_heads": 2,
        "is_causal": True,
        "use_bias": True,
        "use_qk_norm": True,
        "use_rope": True,
    }
    unfused = GroupedQueryAttention(**kwargs, use_fused_projections=False)
    fused = GroupedQueryAttention(**kwargs, use_fused_projections=True)

    assert hasattr(fused, "qkv_projection")
    assert not hasattr(fused, "query_projection")
    assert sum(p.numel() for p in fused.parameters()) == sum(
        p.numel() for p in unfused.parameters()
    )

    with torch.no_grad():
        fused.qkv_projection.weight.copy_(
            torch.cat(
                [
                    unfused.query_projection.weight,
                    unfused.key_projection.weight,
                    unfused.value_projection.weight,
                ],
                dim=0,
            )
        )
        assert fused.qkv_projection.bias is not None
        assert (
            unfused.query_projection.bias is not None
            and unfused.key_projection.bias is not None
            and unfused.value_projection.bias is not None
        )
        fused.qkv_projection.bias.copy_(
            torch.cat(
                [
                    unfused.query_projection.bias,
                    unfused.key_projection.bias,
                    unfused.value_projection.bias,
                ],
                dim=0,
            )
        )
        fused.output_projection.load_state_dict(unfused.output_projection.state_dict())
        assert fused.q_norm is not None and unfused.q_norm is not None
        assert fused.k_norm is not None and unfused.k_norm is not None
        fused.q_norm.load_state_dict(unfused.q_norm.state_dict())
        fused.k_norm.load_state_dict(unfused.k_norm.state_dict())

    base_x = torch.randn(2, 6, 32)
    x_unfused = base_x.clone().requires_grad_(True)
    x_fused = base_x.clone().requires_grad_(True)

    out_unfused = unfused(x_unfused)["output"]
    out_fused = fused(x_fused)["output"]
    torch.testing.assert_close(out_fused, out_unfused, atol=1e-5, rtol=1e-5)

    grad_out = torch.randn_like(out_unfused)
    out_unfused.backward(grad_out)
    out_fused.backward(grad_out)

    assert x_fused.grad is not None and x_unfused.grad is not None
    torch.testing.assert_close(x_fused.grad, x_unfused.grad, atol=1e-5, rtol=1e-5)
    assert fused.qkv_projection.weight.grad is not None
    assert (
        unfused.query_projection.weight.grad is not None
        and unfused.key_projection.weight.grad is not None
        and unfused.value_projection.weight.grad is not None
    )
    expected_qkv_grad = torch.cat(
        [
            unfused.query_projection.weight.grad,
            unfused.key_projection.weight.grad,
            unfused.value_projection.weight.grad,
        ],
        dim=0,
    )
    torch.testing.assert_close(
        fused.qkv_projection.weight.grad, expected_qkv_grad, atol=1e-5, rtol=1e-5
    )
