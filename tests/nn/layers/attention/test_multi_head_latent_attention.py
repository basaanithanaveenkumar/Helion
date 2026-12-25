"""Unit tests for Helion's MultiHeadLatentAttention (MLA) layer."""

import pytest
import torch

from helion.nn.layers.attention import MultiHeadLatentAttention


def test_output_dict_keys_and_shapes_without_q_lora() -> None:
    """Spec §5 (MLA): returns output, weights, kv_latent, query, key, value with shapes."""
    torch.manual_seed(201)
    mla = MultiHeadLatentAttention(
        model_dim=32,
        num_heads=4,
        kv_lora_rank=12,
        qk_nope_head_dim=6,
        qk_rope_head_dim=4,
        v_head_dim=8,
        q_lora_rank=None,
    )
    tokens = torch.randn(2, 5, 32)
    res = mla(tokens)

    expected_keys = {"output", "weights", "kv_latent", "query", "key", "value"}
    assert expected_keys.issubset(res.keys())
    assert res["output"].shape == (2, 5, 32)
    assert res["weights"].shape == (2, 4, 5, 5)
    assert res["kv_latent"].shape == (2, 5, 12)
    assert res["query"].shape == (2, 4, 5, 10)
    assert res["key"].shape == (2, 4, 5, 10)
    assert res["value"].shape == (2, 4, 5, 8)

    # Softmax probabilities sum to 1 along key dimension (fp32 ~1e-6).
    torch.testing.assert_close(
        res["weights"].sum(dim=-1),
        torch.ones(2, 4, 5),
        atol=1e-6,
        rtol=1e-6,
    )


@pytest.mark.parametrize("use_bias", [False, True])
def test_with_q_lora_rank_and_bias_variants(use_bias: bool) -> None:
    """Spec §5 (MLA): low-rank Q compression (q_lora_rank) works with and without bias."""
    torch.manual_seed(202)
    mla = MultiHeadLatentAttention(
        model_dim=32,
        num_heads=4,
        kv_lora_rank=10,
        qk_nope_head_dim=6,
        qk_rope_head_dim=4,
        v_head_dim=8,
        q_lora_rank=16,
        use_bias=use_bias,
    )
    res = mla(torch.randn(2, 6, 32))
    assert res["output"].shape == (2, 6, 32)
    assert res["kv_latent"].shape == (2, 6, 10)
    assert torch.isfinite(res["output"]).all()
    torch.testing.assert_close(
        res["weights"].sum(dim=-1),
        torch.ones(2, 4, 6),
        atol=1e-6,
        rtol=1e-6,
    )


def test_shared_decoupled_k_rope_and_position_sensitivity() -> None:
    """Spec §5 (MLA): k_rope is shared across heads and decoupled RoPE encodes position."""
    torch.manual_seed(203)
    nope_dim = 6
    rope_dim = 4
    mla = MultiHeadLatentAttention(
        model_dim=32,
        num_heads=4,
        kv_lora_rank=12,
        qk_nope_head_dim=nope_dim,
        qk_rope_head_dim=rope_dim,
        v_head_dim=8,
        q_lora_rank=16,
        is_causal=False,
    )
    mla.eval()

    # Feed identical token vectors at every position t = 0..4.
    base_token = torch.randn(2, 1, 32)
    repeated_tokens = base_token.expand(2, 5, 32).clone()
    res = mla(repeated_tokens)

    # Shared k_rope expanded across num_heads must match identically across heads.
    k_rope = res["key"][..., nope_dim:]
    for head_idx in range(1, 4):
        torch.testing.assert_close(
            k_rope[:, head_idx],
            k_rope[:, 0],
            atol=1e-6,
            rtol=1e-6,
        )

    # Pointwise kv_latent and nope slices are position-invariant on identical tokens.
    for pos in range(1, 5):
        torch.testing.assert_close(
            res["kv_latent"][:, pos, :],
            res["kv_latent"][:, 0, :],
            atol=1e-6,
            rtol=1e-6,
        )
        torch.testing.assert_close(
            res["query"][:, :, pos, :nope_dim],
            res["query"][:, :, 0, :nope_dim],
            atol=1e-6,
            rtol=1e-6,
        )
        torch.testing.assert_close(
            res["key"][:, :, pos, :nope_dim],
            res["key"][:, :, 0, :nope_dim],
            atol=1e-6,
            rtol=1e-6,
        )

    # Decoupled RoPE slices vary across positions while keeping constant L2 norm (~1e-5).
    q_rope = res["query"][..., nope_dim:]
    assert not torch.allclose(q_rope[:, :, 0, :], q_rope[:, :, 1, :], atol=1e-4)
    assert not torch.allclose(k_rope[:, :, 0, :], k_rope[:, :, 1, :], atol=1e-4)

    q_rope_norms = torch.linalg.vector_norm(q_rope, dim=-1)
    for pos in range(1, 5):
        torch.testing.assert_close(
            q_rope_norms[:, :, pos],
            q_rope_norms[:, :, 0],
            atol=1e-5,
            rtol=1e-5,
        )


def test_causal_masking_and_future_perturbation_invariance() -> None:
    """Spec §5 (MLA): is_causal=True blocks attention and gradients from future positions."""
    torch.manual_seed(204)
    mla = MultiHeadLatentAttention(
        model_dim=24,
        num_heads=3,
        kv_lora_rank=8,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=6,
        q_lora_rank=12,
        is_causal=True,
    )
    mla.eval()

    tokens_a = torch.randn(2, 6, 24)
    tokens_b = tokens_a.clone()
    tokens_b[:, 4:, :] -= 25.0

    out_a = mla(tokens_a)
    out_b = mla(tokens_b)

    assert torch.count_nonzero(torch.triu(out_a["weights"], diagonal=1)).item() == 0
    # Causal prefix t < 4 must be invariant to perturbations at t >= 4 (fp32 ~1e-6).
    torch.testing.assert_close(
        out_a["output"][:, :4, :],
        out_b["output"][:, :4, :],
        atol=1e-6,
        rtol=1e-6,
    )

    tokens_grad = tokens_a.clone().requires_grad_(True)
    mla(tokens_grad)["output"][:, 2, :].sum().backward()
    assert tokens_grad.grad is not None
    assert torch.count_nonzero(tokens_grad.grad[:, 3:, :]).item() == 0


def test_masks_and_fully_masked_row_nan_safety() -> None:
    """Spec §5 (Shared Attention & MLA): handles bool/additive masks and all-masked rows."""
    torch.manual_seed(205)
    mla = MultiHeadLatentAttention(
        model_dim=24,
        num_heads=3,
        kv_lora_rank=8,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=6,
        is_causal=False,
    )
    tokens = torch.randn(2, 4, 24)

    bool_mask = torch.tensor([[True, True, False, False], [True, False, True, False]])
    res_bool = mla(tokens, attention_mask=bool_mask)
    assert torch.count_nonzero(res_bool["weights"][0, :, :, 2:]).item() == 0

    all_false = torch.zeros(2, 4, dtype=torch.bool)
    res_empty = mla(tokens, attention_mask=all_false)
    assert not torch.isnan(res_empty["weights"]).any()
    assert not torch.isnan(res_empty["output"]).any()
    assert torch.count_nonzero(res_empty["weights"]).item() == 0


def test_dynamic_rope_extension_beyond_max_seq_len() -> None:
    """Spec §5 (MLA & RotaryEmbedding): MLA handles sequences exceeding initial max_seq_len."""
    torch.manual_seed(206)
    mla = MultiHeadLatentAttention(
        model_dim=24,
        num_heads=3,
        kv_lora_rank=8,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=6,
        max_seq_len=4,
    )
    res = mla(torch.randn(1, 9, 24))
    assert res["output"].shape == (1, 9, 24)
    assert torch.isfinite(res["output"]).all()


@pytest.mark.parametrize("q_lora_rank", [None, 12])
def test_gradient_flow_determinism_and_state_dict_round_trip(
    q_lora_rank: int | None,
) -> None:
    """Spec §5 (MLA): gradients reach all params, eval is deterministic, state_dict loads."""
    torch.manual_seed(207)
    kwargs: dict[str, object] = {
        "model_dim": 24,
        "num_heads": 3,
        "kv_lora_rank": 8,
        "qk_nope_head_dim": 4,
        "qk_rope_head_dim": 4,
        "v_head_dim": 6,
        "q_lora_rank": q_lora_rank,
        "use_bias": True,
    }
    mla = MultiHeadLatentAttention(**kwargs)  # type: ignore[arg-type]
    mla.eval()
    tokens = torch.randn(2, 5, 24, requires_grad=True)

    res_1 = mla(tokens)
    res_2 = mla(tokens.detach())
    assert torch.equal(res_1["output"].detach(), res_2["output"])

    res_1["output"].pow(2).mean().backward()
    assert tokens.grad is not None
    assert torch.isfinite(tokens.grad).all()
    assert tokens.grad.abs().sum().item() > 0.0
    for name, param in mla.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all()

    cloned = MultiHeadLatentAttention(**kwargs)  # type: ignore[arg-type]
    cloned.load_state_dict(mla.state_dict())
    cloned.eval()
    res_cloned = cloned(tokens.detach())
    torch.testing.assert_close(res_cloned["output"], res_2["output"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        res_cloned["kv_latent"],
        res_2["kv_latent"],
        atol=1e-6,
        rtol=1e-6,
    )


@pytest.mark.parametrize(
    "bad_overrides",
    [
        {"model_dim": 0},
        {"num_heads": 0},
        {"kv_lora_rank": 0},
        {"qk_nope_head_dim": 0},
        {"qk_rope_head_dim": -2},
        {"qk_rope_head_dim": 3},  # must be non-negative even
        {"v_head_dim": 0},
        {"q_lora_rank": 0},
        {"q_lora_rank": -8},
        {"dropout": -0.1},
        {"dropout": 1.0},
        {"max_seq_len": 0},
        {"rope_base": 0.0},
    ],
)
def test_invalid_config_and_inputs_raise_value_error(
    bad_overrides: dict[str, object],
) -> None:
    """Spec §5 (MLA): invalid dimensions, odd rope dim, or bad inputs raise ValueError."""
    base_kwargs: dict[str, object] = {
        "model_dim": 24,
        "num_heads": 3,
        "kv_lora_rank": 8,
        "qk_nope_head_dim": 4,
        "qk_rope_head_dim": 4,
        "v_head_dim": 6,
    }
    merged = {**base_kwargs, **bad_overrides}
    with pytest.raises(ValueError):
        MultiHeadLatentAttention(**merged)  # type: ignore[arg-type]

    valid = MultiHeadLatentAttention(**base_kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        valid(torch.randn(5, 24))
    with pytest.raises(ValueError):
        valid(torch.randn(2, 5, 20))
    with pytest.raises(ValueError):
        valid(torch.randn(2, 5, 24), attention_mask=torch.ones(2, 6, dtype=torch.bool))
