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
