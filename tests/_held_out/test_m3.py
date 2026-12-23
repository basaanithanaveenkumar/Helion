"""Held-out end-to-end architecture, stability, and behaviour audits for Milestone M3."""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml

from helion.core.builder import build_from_config
from helion.core.nodes.graph_validator import GraphValidator
from helion.core.nodes.recipe_runner import RecipeRunner
from helion.core.nodes.sequential_expander import SequentialModelExpander
from helion.core.registry import MODELS
from helion.losses.composite.weighted_sum import WeightedSum
from helion.losses.objectives.cross_entropy import CrossEntropyLoss
from helion.losses.objectives.mtp_loss import MtpLoss
from helion.losses.regularizers.moe_balance_loss import MoeBalanceLoss
from helion.losses.regularizers.z_loss import ZLoss
from helion.nn.blocks.moe.deepseek_moe import DeepSeekMoE
from helion.nn.layers.attention.grouped_query_attention import GroupedQueryAttention
from helion.nn.layers.moe.top_k_router import TopKRouter
from helion.nn.models.llm.helion_lm import HelionLM

MODELS_CFG_DIR = Path(__file__).resolve().parents[2] / "configs" / "models"


def test_held_out_gqa_extensions_and_logit_softcap_bounds_extreme_inputs() -> None:
    """Spec §5 (M3 GQA & Softcap Diagnostic): bounds attention_logit_max <= cap on spikes."""
    torch.manual_seed(601)
    # Default GQA keeps M0 compatibility while exposing scalar attention_logit_max.
    gqa_default = GroupedQueryAttention(model_dim=32, num_heads=4, num_kv_heads=2)
    gqa_default.eval()

    extreme_tokens = torch.randn(2, 8, 32) * 500.0
    uncapped = gqa_default(extreme_tokens)
    assert "attention_logit_max" in uncapped
    assert uncapped["attention_logit_max"].shape == ()
    assert uncapped["attention_logit_max"].item() > 100.0

    cap = 15.0
    gqa_capped = GroupedQueryAttention(
        model_dim=32,
        num_heads=4,
        num_kv_heads=2,
        use_qk_norm=True,
        use_rope=True,
        logit_softcap=cap,
    )
    gqa_capped.eval()
    capped = gqa_capped(extreme_tokens)
    assert capped["output"].shape == (2, 8, 32)
    assert capped["attention_logit_max"].shape == ()
    assert capped["attention_logit_max"].item() <= cap + 1e-5
    assert torch.isfinite(capped["output"]).all()


def test_held_out_z_loss_damps_exploding_logits_while_preserving_ce_training() -> None:
    """Spec §5 (M3 ZLoss Diagnostic): ZLoss pulls down exploding logsumexp^2 during SGD."""
    torch.manual_seed(602)
    logits = nn.Parameter(torch.randn(2, 6, 32) * 40.0 + 100.0)
    labels = torch.randint(0, 32, (2, 6))

    ce_fn = CrossEntropyLoss()
    z_fn = ZLoss(coeff=2e-2)
    combo = WeightedSum(weights={"ce": 1.0, "z": 1.0})
    # With N=12 rows, 2*coeff*lr/N = 0.20 < 1 contracts lse^2 well below 0.4x in 25 steps.
    opt = torch.optim.SGD([logits], lr=60.0)

    start_lse_sq = torch.logsumexp(logits.detach(), dim=-1).pow(2).mean().item()
    for _ in range(25):
        opt.zero_grad()
        total = combo({"ce": ce_fn(logits, labels)["loss"], "z": z_fn(logits)["loss"]})
        total["loss"].backward()
        opt.step()

    end_lse_sq = torch.logsumexp(logits.detach(), dim=-1).pow(2).mean().item()
    assert end_lse_sq < start_lse_sq * 0.4


def test_held_out_router_bias_balancing_and_moe_gradient_integrity() -> None:
    """Spec §5 (M3 TopKRouter & DeepSeekMoE): no_grad bias balancing + full expert grads."""
    torch.manual_seed(603)
    router = TopKRouter(model_dim=16, num_experts=4, top_k=2)
    assert router.expert_bias.requires_grad is False

    # Construct load where experts 0 and 1 are overloaded and 2 and 3 are starved.
    probe_out = router(torch.randn(2, 6, 16))
    mass = max(float(probe_out["expert_load"].sum().item()), 1.0)
    load = torch.tensor([0.6 * mass, 0.4 * mass, 0.0, 0.0])

    before_bias = router.expert_bias.clone()
    router.update_bias(load, rate=0.02)
    assert router.expert_bias.requires_grad is False
    assert router.expert_bias[0].item() < before_bias[0].item()
    assert router.expert_bias[1].item() < before_bias[1].item()
    assert router.expert_bias[2].item() > before_bias[2].item()
    assert router.expert_bias[3].item() > before_bias[3].item()

    moe = DeepSeekMoE(
        model_dim=16,
        expert_hidden_dim=24,
        num_routed_experts=4,
        top_k=4,
        num_shared_experts=1,
    )
    x = torch.randn(2, 5, 16, requires_grad=True)
    moe_out = moe(x)
    aux_term = MoeBalanceLoss(1e-2)(moe_out["seq_aux_loss"])["loss"]
    (moe_out["output"].pow(2).mean() + aux_term).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, param in moe.named_parameters():
        assert param.grad is not None and param.grad.abs().sum().item() > 0.0, name


def test_held_out_helion_lm_full_objective_step_causality_and_yaml_configs() -> None:
    """Spec §4 & §5 (M3 HelionLM): causal RoPE/Sinusoidal, MTP+Z+MoE loss step, and YAMLs."""
    torch.manual_seed(604)
    model = HelionLM(
        vocab_size=64,
        model_dim=32,
        num_layers=3,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_dim=64,
        first_k_dense_layers=1,
        num_routed_experts=4,
        num_shared_experts=1,
        top_k=2,
        expert_hidden_dim=24,
        positional_encoding="rope",
        use_qk_norm=True,
        use_mtp_head=True,
        mtp_num_offsets=3,
        logit_softcap=20.0,
    )
    model.eval()

    ids = torch.randint(0, 64, (2, 8))
    labels = torch.randint(0, 64, (2, 8))
    loss_mask = torch.ones(2, 8, dtype=torch.float32)
    loss_mask[:, -1] = 0.0

    # Causal check: changing token at t=7 cannot alter logits at t <= 6.
    ids_alt = ids.clone()
    ids_alt[:, 7] = (ids_alt[:, 7] + 13) % 64
    out_main = model(ids)
    out_alt = model(ids_alt)
    torch.testing.assert_close(
        out_alt["logits"][:, :7, :],
        out_main["logits"][:, :7, :],
        atol=1e-5,
        rtol=1e-5,
    )

    # Full composite pretraining loss backward pass.
    model.train()
    fwd = model(ids)
    assert fwd["mtp_logits"] is not None
    ce = CrossEntropyLoss()(fwd["logits"], labels, loss_mask=loss_mask)["loss"]
    mtp = MtpLoss()(fwd["mtp_logits"], labels, loss_mask=loss_mask)["loss"]
    z_reg = ZLoss(1e-4)(fwd["logits"])["loss"]
    moe_reg = MoeBalanceLoss(1e-3)(fwd["aux_losses"]["moe_balance"])["loss"]
    total = WeightedSum({"ce": 1.0, "mtp": 0.3, "z": 1.0, "moe": 1.0})(
        {"ce": ce, "mtp": mtp, "z": z_reg, "moe": moe_reg}
    )["loss"]
    total.backward()
    assert torch.isfinite(total)

    # Sinusoidal PE + default CausalLmHead (mtp_logits is None).
    sin_model = HelionLM(
        vocab_size=64,
        model_dim=32,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        ffn_hidden_dim=64,
        positional_encoding="sinusoidal",
        use_mtp_head=False,
    )
    sin_out = sin_model(ids)
    assert sin_out["mtp_logits"] is None
    assert sin_out["logits"].shape == (2, 8, 64)

    # Inline tiny HelionLM build + Section 9 validation for deepseek_v4_pro_moe.yaml.
    smoke_cfg: dict[str, Any] = {
        "type": "helion_lm", "vocab_size": 544, "model_dim": 32, "num_layers": 2,
        "num_heads": 4, "num_kv_heads": 2, "ffn_hidden_dim": 64, "max_seq_len": 32,
    }
    smoke = build_from_config(smoke_cfg, registry=MODELS)
    assert isinstance(smoke, HelionLM)

    v4_raw = yaml.safe_load((MODELS_CFG_DIR / "deepseek_v4_pro_moe.yaml").read_text("utf-8"))
    m_name, v4_cfg, merged = SequentialModelExpander().expand(
        v4_raw, RecipeRunner().load_block_defs()
    )
    order = GraphValidator(merged).validate(v4_cfg, level="model", node_path=m_name)
    assert order == ["embed", "dense_layers", "moe_layers", "norm", "lm_head", "mtp_head"]
