"""Unit tests for Helion's DeepSeek-V3 style TopKRouter with aux-loss-free bias balancing."""

import pytest
import torch

from helion.core.registry import LAYERS
from helion.nn.layers.moe.top_k_router import TopKRouter


def test_top_k_router_registered_in_layers_registry() -> None:
    """Spec §5 (M3 TopKRouter): TopKRouter is registered in LAYERS under 'top_k_router'."""
    assert "top_k_router" in LAYERS
    assert LAYERS.get("top_k_router") is TopKRouter


def test_output_dict_shapes_distinct_indices_and_non_grad_expert_bias() -> None:
    """Spec §5 (M3 TopKRouter): returns router_logits, gates, indices, load; bias no_grad."""
    torch.manual_seed(431)
    router = TopKRouter(model_dim=16, num_experts=6, top_k=2)

    assert router.expert_bias.shape == (6,)
    assert router.expert_bias.requires_grad is False
    param_ids = {id(p) for p in router.parameters()}
    assert id(router.expert_bias) not in param_ids
    assert "expert_bias" in router.state_dict()

    tokens = torch.randn(2, 5, 16)
    res = router(tokens)
    assert set(res.keys()) == {"router_logits", "gates", "indices", "expert_load"}
    assert res["router_logits"].shape == (2, 5, 6)
    assert res["gates"].shape == (2, 5, 2)
    assert res["indices"].shape == (2, 5, 2)
    assert res["indices"].dtype == torch.int64
    assert res["expert_load"].shape == (6,)

    assert (res["gates"] > 0.0).all()
    assert (res["indices"] >= 0).all() and (res["indices"] < 6).all()
    # Top-2 selected indices for each token must be distinct experts.
    assert (res["indices"][..., 0] != res["indices"][..., 1]).all()
    assert (res["expert_load"] >= 0.0).all()


def test_update_bias_raises_underloaded_and_lowers_overloaded_experts() -> None:
    """Spec §5 (M3 TopKRouter): update_bias adjusts bias under no_grad and steers routing."""
    torch.manual_seed(432)
    router = TopKRouter(model_dim=12, num_experts=4, top_k=1)
    tokens = torch.randn(2, 8, 12)
    initial_out = router(tokens)

    total_mass = float(initial_out["expert_load"].sum().item())
    if total_mass <= 0.0:
        total_mass = 1.0
    # Expert 0 has 100% of load (overloaded); experts 1..3 have 0 load (underloaded).
    skewed_load = torch.tensor([total_mass, 0.0, 0.0, 0.0])

    bias_before = router.expert_bias.clone()
    router.update_bias(skewed_load, rate=0.05)

    assert router.expert_bias.requires_grad is False
    assert router.expert_bias[0].item() < bias_before[0].item()
    for idx in (1, 2, 3):
        assert router.expert_bias[idx].item() > bias_before[idx].item()

    # Large bias shift steers selection to expert 3 without changing underlying gates formula.
    for _ in range(40):
        router.update_bias(torch.tensor([total_mass, total_mass, total_mass, 0.0]), rate=0.5)
    steered = router(tokens)
    assert (steered["indices"] == 3).all()


def test_gates_gradient_flow_excludes_selection_bias() -> None:
    """Spec §5 (M3 TopKRouter): gradients flow from gates to router weights and tokens."""
    torch.manual_seed(433)
    router = TopKRouter(model_dim=8, num_experts=4, top_k=2)
    tokens = torch.randn(2, 4, 8, requires_grad=True)

    res = router(tokens)
    res["gates"].sum().backward()
    assert tokens.grad is not None and torch.isfinite(tokens.grad).all()
    for param in router.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
    assert router.expert_bias.grad is None


@pytest.mark.parametrize(
    ("model_dim", "num_experts", "top_k"),
    [(0, 4, 2), (8, 0, 1), (8, 4, 0), (8, 4, 5), (8, -2, 1)],
)
def test_invalid_router_hyperparameters_raise_value_error(
    model_dim: int,
    num_experts: int,
    top_k: int,
) -> None:
    """Spec §5 (M3 TopKRouter): bad dims or top_k outside [1, num_experts] raises ValueError."""
    with pytest.raises(ValueError):
        TopKRouter(model_dim=model_dim, num_experts=num_experts, top_k=top_k)


def test_router_softmax_balancing_variants_and_z_loss() -> None:
    """TopKRouter supports softmax scoring, aux_loss/none balancing, and router z-loss."""
    torch.manual_seed(434)
    tokens = torch.randn(2, 4, 8)
    router = TopKRouter(
        model_dim=8, num_experts=4, top_k=2,
        scoring="softmax", balancing="aux_loss", router_z_loss_coeff=1e-3,
    )
    res = router(tokens)
    assert res["gates"].shape == (2, 4, 2)
    z_loss = router.compute_router_z_loss(res["router_logits"])
    assert z_loss.shape == () and z_loss.item() > 0.0
    bias_before = router.expert_bias.clone()
    router.update_bias(res["expert_load"], rate=0.1)
    torch.testing.assert_close(router.expert_bias, bias_before)
    with pytest.raises(ValueError):
        TopKRouter(8, 4, 2, scoring="invalid")
    with pytest.raises(ValueError):
        TopKRouter(8, 4, 2, balancing="invalid")
