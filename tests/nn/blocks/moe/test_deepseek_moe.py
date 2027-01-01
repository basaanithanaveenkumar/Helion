"""Unit tests for Helion's DeepSeekMoE block (routed + shared SwiGLU experts)."""

import pytest
import torch

from helion.core.registry import BLOCKS
from helion.nn.blocks.moe.deepseek_moe import DeepSeekMoE


def test_deepseek_moe_registered_in_blocks_registry() -> None:
    """Spec §5 (M3 DeepSeekMoE): DeepSeekMoE is registered in BLOCKS as 'deepseek_moe'."""
    assert "deepseek_moe" in BLOCKS
    assert BLOCKS.get("deepseek_moe") is DeepSeekMoE


def test_output_dict_shapes_determinism_and_shared_plus_routed_contribution() -> None:
    """Spec §5 (M3 DeepSeekMoE): returns output, router_logits, expert_load, seq_aux_loss."""
    torch.manual_seed(451)
    moe = DeepSeekMoE(
        model_dim=16,
        expert_hidden_dim=24,
        num_routed_experts=4,
        top_k=2,
        num_shared_experts=1,
    )
    moe.eval()
    tokens = torch.randn(2, 6, 16)

    res_1 = moe(tokens)
    res_2 = moe(tokens)
    assert set(res_1.keys()) == {"output", "router_logits", "expert_load", "seq_aux_loss"}
    assert res_1["output"].shape == (2, 6, 16)
    assert res_1["router_logits"].shape == (2, 6, 4)
    assert res_1["expert_load"].shape == (4,)
    assert res_1["seq_aux_loss"].shape == ()
    assert res_1["seq_aux_loss"].item() >= 0.0
    assert torch.equal(res_1["output"], res_2["output"])


def test_gradient_flow_through_shared_experts_router_and_selected_experts() -> None:
    """Spec §5 (M3 DeepSeekMoE): grads reach shared experts, router, and active experts."""
    torch.manual_seed(452)
    # Use top_k == num_routed_experts so all routed experts are guaranteed active on batch.
    moe = DeepSeekMoE(
        model_dim=16,
        expert_hidden_dim=20,
        num_routed_experts=3,
        top_k=3,
        num_shared_experts=2,
    )
    tokens = torch.randn(3, 5, 16, requires_grad=True)

    res = moe(tokens)
    total = res["output"].pow(2).mean() + 0.01 * res["seq_aux_loss"]
    total.backward()

    assert tokens.grad is not None and torch.isfinite(tokens.grad).all()
    for name, param in moe.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all()
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient on {name}"


def test_update_router_bias_and_state_dict_round_trip() -> None:
    """Spec §5 (M3 DeepSeekMoE): update_router_bias steers routing and state_dict restores."""
    torch.manual_seed(453)
    moe = DeepSeekMoE(
        model_dim=12,
        expert_hidden_dim=16,
        num_routed_experts=4,
        top_k=1,
        num_shared_experts=1,
    )
    moe.eval()
    tokens = torch.randn(2, 6, 12)
    before = moe(tokens)

    mass = max(float(before["expert_load"].sum().item()), 1.0)
    for _ in range(30):
        moe.update_router_bias(torch.tensor([mass, mass, mass, 0.0]), rate=0.4)
    after = moe(tokens)
    assert after["expert_load"][3].item() > before["expert_load"][3].item()

    cloned = DeepSeekMoE(
        model_dim=12,
        expert_hidden_dim=16,
        num_routed_experts=4,
        top_k=1,
        num_shared_experts=1,
    )
    cloned.load_state_dict(moe.state_dict())
    cloned.eval()
    torch.testing.assert_close(cloned(tokens)["output"], after["output"], atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    ("model_dim", "expert_hidden_dim", "num_routed", "top_k", "num_shared"),
    [
        (0, 16, 4, 2, 1),
        (16, 0, 4, 2, 1),
        (16, 16, 0, 1, 1),
        (16, 16, 4, 0, 1),
        (16, 16, 4, 5, 1),
        (16, 16, 4, 2, -1),
    ],
)
def test_invalid_moe_arguments_raise_value_error(
    model_dim: int,
    expert_hidden_dim: int,
    num_routed: int,
    top_k: int,
    num_shared: int,
) -> None:
    """Spec §5 (M3 DeepSeekMoE): invalid dimensions or expert counts raise ValueError."""
    with pytest.raises(ValueError):
        DeepSeekMoE(
            model_dim=model_dim,
            expert_hidden_dim=expert_hidden_dim,
            num_routed_experts=num_routed,
            top_k=top_k,
            num_shared_experts=num_shared,
        )


def test_deepseek_moe_route_replay_record_replay_and_validation() -> None:
    """Route replay records loop-1 routing (scaled aux), skips router on replay, and validates."""
    torch.manual_seed(454)
    moe = DeepSeekMoE(
        model_dim=16,
        expert_hidden_dim=20,
        num_routed_experts=4,
        top_k=2,
        num_shared_experts=1,
    )
    with pytest.raises(ValueError, match="route replay mode"):
        moe.set_route_replay("invalid")

    router_calls = 0
    orig_router_fwd = moe.router.forward

    def _counting_router(*args: object, **kwargs: object) -> dict[str, torch.Tensor]:
        nonlocal router_calls
        router_calls += 1
        return orig_router_fwd(*args, **kwargs)

    moe.router.forward = _counting_router  # type: ignore[method-assign]
    x1 = torch.randn(2, 5, 16)
    x2 = torch.randn(2, 5, 16)

    # Baseline unscaled aux loss on x1.
    moe.set_route_replay("off")
    base_aux = moe(x1)["seq_aux_loss"].detach()

    # Record on loop 1 with scale=4.0.
    router_calls = 0
    moe.set_route_replay("record", scale=4.0)
    rec_out = moe(x1)
    assert router_calls == 1
    assert moe.get_cached_route() is not None
    torch.testing.assert_close(rec_out["seq_aux_loss"], base_aux * 4.0, atol=1e-6, rtol=1e-6)

    # Replay on loop 2 with different activations: router is skipped, aux is 0, experts run on x2.
    moe.set_route_replay("replay", scale=1.0)
    rep_out = moe(x2)
    assert router_calls == 1
    assert rep_out["seq_aux_loss"].item() == 0.0
    assert not torch.allclose(rep_out["output"], rec_out["output"])

    # Resetting to off clears cached route.
    moe.set_route_replay("off")
    assert moe._replay_mode == "off"
    assert moe.get_cached_route() is None


def test_deepseek_moe_mxlinear_pads_to_32_and_matches_plain_linear() -> None:
    """Spec 2.10: MXLinear routed experts pad to multiple of 32; plain nn.Linear does not pad."""
    import torch.nn as nn

    class MXLinear(nn.Linear):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.shape[0] % 32 != 0:
                raise RuntimeError(f"MXLinear requires dim0 % 32 == 0, got {x.shape[0]}")
            return super().forward(x)

    torch.manual_seed(461)
    plain = DeepSeekMoE(
        model_dim=16,
        expert_hidden_dim=20,
        num_routed_experts=4,
        top_k=2,
        num_shared_experts=1,
    )
    torch.manual_seed(461)
    mx = DeepSeekMoE(
        model_dim=16,
        expert_hidden_dim=20,
        num_routed_experts=4,
        top_k=2,
        num_shared_experts=1,
    )
    for expert in mx.routed_experts:
        for attr_name in ("gate_up", "gate", "up", "down"):
            lin = getattr(expert, attr_name, None)
            if isinstance(lin, nn.Linear):
                mx_lin = MXLinear(lin.in_features, lin.out_features, bias=lin.bias is not None)
                mx_lin.load_state_dict(lin.state_dict())
                setattr(expert, attr_name, mx_lin)

    # Spy on plain routed expert input row counts to confirm no padding for plain nn.Linear.
    plain_rows: list[int] = []
    for expert in plain.routed_experts:
        orig_fwd = expert.forward

        def _make_spy(fn: object) -> object:
            def _spy(x: torch.Tensor) -> torch.Tensor:
                plain_rows.append(int(x.shape[0]))
                return fn(x)  # type: ignore[operator]

            return _spy

        expert.forward = _make_spy(orig_fwd)  # type: ignore[method-assign]

    x_plain = torch.randn(2, 7, 16, requires_grad=True)
    x_mx = x_plain.detach().clone().requires_grad_(True)

    out_plain = plain(x_plain)
    out_mx = mx(x_mx)
    torch.testing.assert_close(out_mx["output"], out_plain["output"], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(
        out_mx["seq_aux_loss"], out_plain["seq_aux_loss"], atol=1e-5, rtol=1e-4
    )
    assert any(r % 32 != 0 for r in plain_rows)

    (out_plain["output"].pow(2).mean() + 0.01 * out_plain["seq_aux_loss"]).backward()
    (out_mx["output"].pow(2).mean() + 0.01 * out_mx["seq_aux_loss"]).backward()
    assert x_plain.grad is not None and x_mx.grad is not None
    torch.testing.assert_close(x_mx.grad, x_plain.grad, atol=1e-5, rtol=1e-4)
    for (name, p_plain), (_, p_mx) in zip(
        plain.named_parameters(), mx.named_parameters(), strict=True
    ):
        if p_plain.grad is None:
            assert p_mx.grad is None, name
        else:
            assert p_mx.grad is not None, name
            torch.testing.assert_close(p_mx.grad, p_plain.grad, atol=1e-5, rtol=1e-4, msg=name)


def test_deepseek_moe_matches_reference_expert_loop_and_unselected_experts() -> None:
    """Sort+bincount dispatch matches naive torch.where loop in outputs, grads, and None grads."""
    torch.manual_seed(1234)
    moe = DeepSeekMoE(
        model_dim=32,
        expert_hidden_dim=48,
        num_routed_experts=8,
        top_k=2,
        num_shared_experts=1,
    )
    with torch.no_grad():
        moe.router.expert_bias[0] = -1000.0
        moe.router.expert_bias[7] = -1000.0

    ref_moe = DeepSeekMoE(
        model_dim=32,
        expert_hidden_dim=48,
        num_routed_experts=8,
        top_k=2,
        num_shared_experts=1,
    )
    ref_moe.load_state_dict(moe.state_dict())

    # N*K = 2*17*2 = 68 (non-divisible by 32) with experts 0 and 7 completely unselected.
    tokens = torch.randn(2, 17, 32, requires_grad=True)
    ref_tokens = tokens.detach().clone().requires_grad_(True)

    res = moe(tokens)
    loss = res["output"].pow(2).mean()
    loss.backward()

    # Independent naive reference loop over routed_experts + shared_experts using torch.where.
    route = ref_moe.router(ref_tokens)
    flat_tokens = ref_tokens.reshape(-1, ref_tokens.shape[-1])
    flat_indices = route["indices"].reshape(-1, ref_moe.top_k)
    flat_weights = route["gates"].reshape(-1, ref_moe.top_k)
    routed_out = torch.zeros_like(flat_tokens)
    for expert_idx, expert in enumerate(ref_moe.routed_experts):
        token_idx, slot_idx = torch.where(flat_indices == expert_idx)
        if token_idx.numel() == 0:
            continue
        expert_out = expert(flat_tokens[token_idx])
        weights = flat_weights[token_idx, slot_idx].unsqueeze(-1)
        routed_out.index_add_(0, token_idx, (expert_out * weights).to(routed_out.dtype))
    shared_out = torch.zeros_like(ref_tokens)
    for shared_expert in ref_moe.shared_experts:
        shared_out = shared_out + shared_expert(ref_tokens)
    ref_output = routed_out.view_as(ref_tokens) + shared_out
    ref_loss = ref_output.pow(2).mean()
    ref_loss.backward()

    assert res["expert_load"][0].item() == 0.0
    assert res["expert_load"][7].item() == 0.0
    assert res["seq_aux_loss"].shape == () and res["seq_aux_loss"].item() >= 0.0

    # CPU fp32 deterministic matmul order allows tight 1e-6 tolerance.
    tol = {"atol": 1e-6, "rtol": 1e-6}
    torch.testing.assert_close(res["output"], ref_output, **tol)
    torch.testing.assert_close(res["router_logits"], route["router_logits"], **tol)
    torch.testing.assert_close(res["expert_load"], route["expert_load"], **tol)

    assert tokens.grad is not None and ref_tokens.grad is not None
    torch.testing.assert_close(tokens.grad, ref_tokens.grad, **tol)

    for (name, param), (_, ref_param) in zip(
        moe.named_parameters(), ref_moe.named_parameters(), strict=True
    ):
        if name.startswith(("routed_experts.0.", "routed_experts.7.")):
            assert param.grad is None, f"Unselected expert {name} must have None grad"
            assert ref_param.grad is None, f"Reference unselected expert {name} must have None grad"
        elif ref_param.grad is None:
            assert param.grad is None, f"Expected None grad for {name}"
        else:
            assert param.grad is not None, f"Missing grad for {name}"
            torch.testing.assert_close(param.grad, ref_param.grad, **tol, msg=name)


def test_deepseek_moe_no_torch_where_calls_during_forward_and_backward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sort+bincount dispatch eliminates all torch.where calls in normal and route_replay modes."""

    def _forbid_where(*args: object, **kwargs: object) -> torch.Tensor:
        raise AssertionError("torch.where must not be called in DeepSeekMoE dispatch")

    monkeypatch.setattr(torch, "where", _forbid_where)

    torch.manual_seed(1234)
    moe = DeepSeekMoE(
        model_dim=32,
        expert_hidden_dim=48,
        num_routed_experts=8,
        top_k=2,
        num_shared_experts=1,
    )
    with torch.no_grad():
        moe.router.expert_bias[0] = -1000.0
        moe.router.expert_bias[7] = -1000.0

    # Normal forward + backward with unselected experts.
    tokens = torch.randn(2, 17, 32, requires_grad=True)
    res = moe(tokens)
    assert res["expert_load"][0].item() == 0.0
    (res["output"].pow(2).mean() + 0.01 * res["seq_aux_loss"]).backward()
    assert tokens.grad is not None

    # Route replay (record + replay) forward + backward.
    moe.zero_grad()
    x1 = torch.randn(2, 17, 32, requires_grad=True)
    x2 = torch.randn(2, 17, 32, requires_grad=True)
    moe.set_route_replay("record", scale=3.0)
    res1 = moe(x1)
    moe.set_route_replay("replay", scale=1.0)
    res2 = moe(x2)
    loss = res1["output"].pow(2).mean() + res2["output"].pow(2).mean() + 0.01 * res1["seq_aux_loss"]
    loss.backward()
    assert x1.grad is not None and x2.grad is not None
    moe.set_route_replay("off")


def test_deepseek_moe_state_dict_keys_and_checkpoint_round_trip() -> None:
    """Sort+bincount dispatch preserves exact state_dict keys and checkpoint round-trip outputs."""
    torch.manual_seed(1234)
    moe = DeepSeekMoE(
        model_dim=32,
        expert_hidden_dim=48,
        num_routed_experts=8,
        top_k=2,
        num_shared_experts=1,
    )
    expected_keys = [
        "router.expert_bias",
        "router.gate.weight",
        *[
            f"routed_experts.{idx}.{proj}.weight"
            for idx in range(8)
            for proj in ("gate", "up", "down")
        ],
        "shared_experts.0.gate.weight",
        "shared_experts.0.up.weight",
        "shared_experts.0.down.weight",
    ]
    assert list(moe.state_dict().keys()) == expected_keys

    moe.eval()
    tokens = torch.randn(2, 17, 32)
    orig = moe(tokens)

    restored = DeepSeekMoE(
        model_dim=32,
        expert_hidden_dim=48,
        num_routed_experts=8,
        top_k=2,
        num_shared_experts=1,
    )
    restored.load_state_dict(moe.state_dict())
    restored.eval()
    reloaded = restored(tokens)

    assert torch.equal(reloaded["output"], orig["output"])
    assert torch.equal(reloaded["seq_aux_loss"], orig["seq_aux_loss"])
