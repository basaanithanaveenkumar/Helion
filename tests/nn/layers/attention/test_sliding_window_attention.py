"""Unit tests for Helion's SlidingWindowAttention (SWA) layer."""

import pytest
import torch
import torch.nn as nn

from helion.nn.layers.attention import GroupedQueryAttention, SlidingWindowAttention


def _copy_matching_weights(src: nn.Module, dst: nn.Module) -> None:
    """Copy projection weights from GQA to SWA regardless of private attribute naming."""
    src_state = src.state_dict()
    dst_state = dst.state_dict()
    if src_state.keys() == dst_state.keys():
        dst.load_state_dict(src_state)
        return
    assert len(src_state) == len(dst_state)
    remapped = dict(zip(dst_state.keys(), src_state.values(), strict=True))
    dst.load_state_dict(remapped)


def test_output_dict_keys_and_shapes() -> None:
    """Spec §5 (SlidingWindowAttention): returns output, weights, query, key, value dicts."""
    torch.manual_seed(301)
    swa = SlidingWindowAttention(
        model_dim=32,
        num_heads=4,
        num_kv_heads=2,
        window_size=3,
        is_causal=True,
    )
    res = swa(torch.randn(2, 7, 32))

    assert {"output", "weights", "query", "key", "value"}.issubset(res.keys())
    assert res["output"].shape == (2, 7, 32)
    assert res["weights"].shape == (2, 4, 7, 7)
    assert res["query"].shape == (2, 4, 7, 8)
    assert res["key"].ndim == 4
    assert res["key"].shape[0] == 2
    assert res["key"].shape[1] in (2, 4)
    assert res["key"].shape[2:] == (7, 8)
    assert res["value"].shape == res["key"].shape


def test_causal_window_support_and_zero_outside_window() -> None:
    """Spec §5 (SWA): causal mode attends strictly to i - window_size + 1 <= j <= i."""
    torch.manual_seed(302)
    seq_len = 7
    window = 3
    swa = SlidingWindowAttention(
        model_dim=16,
        num_heads=4,
        num_kv_heads=2,
        window_size=window,
        is_causal=True,
    )
    weights = swa(torch.randn(2, seq_len, 16))["weights"]

    for i in range(seq_len):
        for j in range(seq_len):
            in_window = (i - window + 1) <= j <= i
            entries = weights[:, :, i, j]
            if in_window:
                assert (entries > 0.0).all()
            else:
                assert torch.count_nonzero(entries).item() == 0

    # Unmasked rows inside causal window sum to 1.0 (fp32 ~1e-6).
    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones(2, 4, seq_len),
        atol=1e-6,
        rtol=1e-6,
    )


def test_non_causal_window_support_and_zero_outside_window() -> None:
    """Spec §5 (SWA): non-causal mode attends strictly to |i - j| < window_size."""
    torch.manual_seed(303)
    seq_len = 6
    window = 2
    swa = SlidingWindowAttention(
        model_dim=16,
        num_heads=4,
        num_kv_heads=2,
        window_size=window,
        is_causal=False,
    )
    weights = swa(torch.randn(2, seq_len, 16))["weights"]

    for i in range(seq_len):
        for j in range(seq_len):
            entries = weights[:, :, i, j]
            if abs(i - j) < window:
                assert (entries > 0.0).all()
            else:
                assert torch.count_nonzero(entries).item() == 0

    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones(2, 4, seq_len),
        atol=1e-6,
        rtol=1e-6,
    )


@pytest.mark.parametrize("is_causal", [True, False])
def test_window_size_one_yields_identity_attention(is_causal: bool) -> None:
    """Spec §5 (SWA): window_size=1 restricts each query i to attend solely to j == i."""
    torch.manual_seed(304)
    seq_len = 5
    swa = SlidingWindowAttention(
        model_dim=16,
        num_heads=4,
        num_kv_heads=1,
        window_size=1,
        is_causal=is_causal,
    )
    weights = swa(torch.randn(2, seq_len, 16))["weights"]
    expected = torch.eye(seq_len).view(1, 1, seq_len, seq_len).expand(2, 4, seq_len, seq_len)

    # Single-element softmax per row equals 1 on diagonal and 0 off-diagonal (~1e-6).
    torch.testing.assert_close(weights, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("is_causal", [True, False])
@pytest.mark.parametrize("window_size", [6, 10])
def test_exact_equivalence_with_gqa_when_window_covers_sequence(
    is_causal: bool,
    window_size: int,
) -> None:
    """Spec §5 (SWA): matches GroupedQueryAttention numerically when window_size >= T."""
    seq_len = 6
    torch.manual_seed(305)
    gqa = GroupedQueryAttention(
        model_dim=24,
        num_heads=4,
        num_kv_heads=2,
        is_causal=is_causal,
        use_bias=True,
    )
    torch.manual_seed(305)
    swa = SlidingWindowAttention(
        model_dim=24,
        num_heads=4,
        num_kv_heads=2,
        window_size=window_size,
        is_causal=is_causal,
        use_bias=True,
    )
    _copy_matching_weights(gqa, swa)
    gqa.eval()
    swa.eval()

    tokens = torch.randn(2, seq_len, 24)
    gqa_out = gqa(tokens)
    swa_out = swa(tokens)

    # Identical projections and active mask set yield identical fp32 outputs (~1e-6).
    torch.testing.assert_close(swa_out["weights"], gqa_out["weights"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(swa_out["output"], gqa_out["output"], atol=1e-6, rtol=1e-6)


def test_zero_leakage_outside_window_perturbation_and_gradients() -> None:
    """Spec §5 (SWA): tokens outside local window have zero forward or gradient influence."""
    torch.manual_seed(306)
    # Causal window_size=3: query i=4 attends only to j in {2, 3, 4}.
    causal_swa = SlidingWindowAttention(
        model_dim=16,
        num_heads=4,
        num_kv_heads=2,
        window_size=3,
        is_causal=True,
    )
    causal_swa.eval()

    base_tokens = torch.randn(2, 7, 16)
    perturbed = base_tokens.clone()
    perturbed[:, 0, :] += 100.0
    perturbed[:, 1, :] -= 100.0
    perturbed[:, 5:, :] += 100.0

    out_base = causal_swa(base_tokens)["output"]
    out_pert = causal_swa(perturbed)["output"]
    torch.testing.assert_close(out_base[:, 4, :], out_pert[:, 4, :], atol=1e-6, rtol=1e-6)

    grad_in = base_tokens.clone().requires_grad_(True)
    causal_swa(grad_in)["output"][:, 4, :].sum().backward()
    assert grad_in.grad is not None
    assert torch.count_nonzero(grad_in.grad[:, :2, :]).item() == 0
    assert torch.count_nonzero(grad_in.grad[:, 5:, :]).item() == 0

    # Non-causal window_size=2: query i=3 attends only to j in {2, 3, 4}.
    bi_swa = SlidingWindowAttention(
        model_dim=16,
        num_heads=4,
        num_kv_heads=2,
        window_size=2,
        is_causal=False,
    )
    bi_swa.eval()
    grad_bi = base_tokens.clone().requires_grad_(True)
    bi_swa(grad_bi)["output"][:, 3, :].sum().backward()
    assert grad_bi.grad is not None
    assert torch.count_nonzero(grad_bi.grad[:, :2, :]).item() == 0
    assert torch.count_nonzero(grad_bi.grad[:, 5:, :]).item() == 0


def test_combined_external_mask_and_fully_masked_row_nan_safety() -> None:
    """Spec §5 (Shared Attention & SWA): intersects window with external mask safely."""
    torch.manual_seed(307)
    swa = SlidingWindowAttention(
        model_dim=16,
        num_heads=4,
        num_kv_heads=2,
        window_size=2,
        is_causal=True,
    )
    tokens = torch.randn(2, 5, 16)

    # Mask out key j=2, while query i=2 causal window is {1, 2}, leaving only j=1 active.
    key_mask = torch.tensor([[True, True, False, True, True]]).expand(2, 5)
    res = swa(tokens, attention_mask=key_mask)
    assert torch.count_nonzero(res["weights"][:, :, 2, 2]).item() == 0
    torch.testing.assert_close(
        res["weights"][:, :, 2, 1],
        torch.ones(2, 4),
        atol=1e-6,
        rtol=1e-6,
    )

    all_false = torch.zeros(2, 5, dtype=torch.bool)
    res_all_masked = swa(tokens, attention_mask=all_false)
    assert not torch.isnan(res_all_masked["weights"]).any()
    assert not torch.isnan(res_all_masked["output"]).any()
    assert torch.count_nonzero(res_all_masked["weights"]).item() == 0


def test_gradient_flow_determinism_and_state_dict_round_trip() -> None:
    """Spec §5 (SWA): gradients reach all params, eval is deterministic, state_dict loads."""
    torch.manual_seed(308)
    swa = SlidingWindowAttention(
        model_dim=16,
        num_heads=4,
        num_kv_heads=2,
        window_size=3,
        is_causal=True,
        use_bias=True,
    )
    swa.eval()
    tokens = torch.randn(2, 6, 16, requires_grad=True)

    res_1 = swa(tokens)
    res_2 = swa(tokens.detach())
    assert torch.equal(res_1["output"].detach(), res_2["output"])

    res_1["output"].pow(2).mean().backward()
    assert tokens.grad is not None
    assert torch.isfinite(tokens.grad).all()
    for name, param in swa.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all()

    restored = SlidingWindowAttention(
        model_dim=16,
        num_heads=4,
        num_kv_heads=2,
        window_size=3,
        is_causal=True,
        use_bias=True,
    )
    restored.load_state_dict(swa.state_dict())
    restored.eval()
    res_restored = restored(tokens.detach())
    torch.testing.assert_close(res_restored["output"], res_2["output"], atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    ("model_dim", "num_heads", "num_kv_heads", "window_size", "dropout"),
    [
        (16, 4, 2, 0, 0.0),
        (16, 4, 2, -3, 0.0),
        (0, 4, 2, 2, 0.0),
        (16, 0, 2, 2, 0.0),
        (16, 4, 0, 2, 0.0),
        (18, 4, 2, 2, 0.0),
        (16, 4, 3, 2, 0.0),
        (16, 4, 2, 2, -0.2),
        (16, 4, 2, 2, 1.0),
    ],
)
def test_invalid_config_and_inputs_raise_value_error(
    model_dim: int,
    num_heads: int,
    num_kv_heads: int,
    window_size: int,
    dropout: float,
) -> None:
    """Spec §5 (SWA): invalid window_size, GQA dims, dropout, or inputs raise ValueError."""
    with pytest.raises(ValueError):
        SlidingWindowAttention(
            model_dim=model_dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            window_size=window_size,
            dropout=dropout,
        )

    valid = SlidingWindowAttention(model_dim=16, num_heads=4, num_kv_heads=2, window_size=2)
    with pytest.raises(ValueError):
        valid(torch.randn(6, 16))
    with pytest.raises(ValueError):
        valid(torch.randn(2, 6, 14))
    with pytest.raises(ValueError):
        valid(torch.randn(2, 6, 16), attention_mask=torch.zeros(2, 6))


def test_swa_fused_vs_unfused_forward_backward_and_param_parity() -> None:
    """Fused QKV SWA matches unfused forward, backward, and param count with QK-Norm/RoPE/gate."""
    torch.manual_seed(309)
    kwargs = {
        "model_dim": 32,
        "num_heads": 4,
        "num_kv_heads": 2,
        "window_size": 4,
        "is_causal": True,
        "use_bias": True,
        "use_qk_norm": True,
        "use_rope": True,
        "use_output_gate": True,
    }
    unfused = SlidingWindowAttention(**kwargs, use_fused_projections=False)
    fused = SlidingWindowAttention(**kwargs, use_fused_projections=True)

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
        assert fused.output_gate is not None and unfused.output_gate is not None
        fused.q_norm.load_state_dict(unfused.q_norm.state_dict())
        fused.k_norm.load_state_dict(unfused.k_norm.state_dict())
        fused.output_gate.load_state_dict(unfused.output_gate.state_dict())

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


def test_fa4_fp32_fallback_still_enforces_sliding_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spec 2.11: fa4 backend with fp32 query and seq_len > window_size enforces sliding window."""

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    torch.manual_seed(310)
    window_size = 3
    seq_len = 8
    swa = SlidingWindowAttention(
        model_dim=16,
        num_heads=4,
        num_kv_heads=2,
        window_size=window_size,
        is_causal=True,
        flash_attention="auto",
    )
    swa.eval()
    swa.fa_dispatch.backend = "fa4"
    assert swa.fa_dispatch.mode != "off"

    orig_project = swa._project_qkv_raw

    def _project_fake_cuda(
        tokens: torch.Tensor, position_offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v = orig_project(tokens, position_offset=position_offset)
        return q.as_subclass(_FakeCudaTensor), k, v

    seen_calls: list[tuple[torch.dtype, torch.Tensor | None]] = []
    orig_fa_forward = swa.fa_dispatch.forward

    def _spy_fa_forward(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor:
        seen_calls.append((query.dtype, kwargs.get("attn_mask")))  # type: ignore[arg-type]
        return orig_fa_forward(query, key, value, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(swa, "_project_qkv_raw", _project_fake_cuda)
    monkeypatch.setattr(swa.fa_dispatch, "forward", _spy_fa_forward)

    base_tokens = torch.randn(2, seq_len, 16, dtype=torch.float32)
    perturbed = base_tokens.clone()
    perturbed[:, 0, :] += 100.0

    with torch.no_grad():
        res_base = swa(base_tokens)
        res_pert = swa(perturbed)

    assert len(seen_calls) == 2
    for q_dtype, mask in seen_calls:
        assert q_dtype == torch.float32
        assert mask is not None and mask.dtype == torch.bool
        assert mask.shape == (1, 1, seq_len, seq_len)
    assert res_base["weights"].numel() == 0

    # Token window_size + 1 (index 4) must not depend on token 0; token 1 (in window) must change.
    torch.testing.assert_close(
        res_base["output"][:, window_size + 1, :],
        res_pert["output"][:, window_size + 1, :],
        atol=1e-6,
        rtol=1e-6,
    )
    torch.testing.assert_close(
        res_base["output"][:, window_size:, :],
        res_pert["output"][:, window_size:, :],
        atol=1e-6,
        rtol=1e-6,
    )
    assert not torch.allclose(res_base["output"][:, 1, :], res_pert["output"][:, 1, :])
