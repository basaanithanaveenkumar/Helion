"""Unit tests for GradientFlowProbe and activation-blowup diagnostics (§5 M3 & M4)."""

import importlib
import inspect
import pkgutil
from typing import Any

import pytest
import torch
import torch.nn as nn

import helion.losses
import helion.nn
from helion.core.errors.gradient_flow_error import GradientFlowError
from helion.core.registry import LAYERS, LOSSES, MODELS
from helion.evaluation.gradient_flow_probe import GradientFlowProbe
from helion.training.engine.train_config import TrainConfig


def _ensure_nn_and_losses_registered() -> None:
    """Import helion.nn and helion.losses packages so registries are populated."""
    for pkg in (helion.nn, helion.losses):
        for mod_info in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
            importlib.import_module(mod_info.name)


def _build_tiny_helion_lm(**overrides: Any) -> nn.Module:
    """Construct a tiny deterministic HelionLM from an inline tiny config dict."""
    _ensure_nn_and_losses_registered()
    cfg: dict[str, Any] = {
        "type": "helion_lm",
        "vocab_size": 128,
        "model_dim": 32,
        "num_layers": 2,
        "num_heads": 4,
        "num_kv_heads": 2,
        "ffn_hidden_dim": 64,
        "first_k_dense_layers": 2,
        "num_routed_experts": 4,
        "num_shared_experts": 1,
        "top_k": 2,
        "expert_hidden_dim": 32,
        "max_seq_len": 32,
        "positional_encoding": "rope",
        "use_qk_norm": True,
        "use_mtp_head": False,
        "mtp_num_offsets": 4,
        "logit_softcap": None,
        "dropout": 0.0,
        "tie_embeddings": False,
    }
    cfg.update(overrides)
    cls = MODELS.get("helion_lm")
    accepted = set(inspect.signature(cls.__init__).parameters) - {"self"}
    return cls(**{k: v for k, v in cfg.items() if k in accepted})


class _BrokenGraphModule(nn.Module):
    """Module with an active parameter, a detached parameter, and a frozen parameter."""

    def __init__(self) -> None:
        super().__init__()
        self.active = nn.Linear(4, 4, bias=False)
        self.detached_weight = nn.Parameter(torch.ones(4, 4))
        self.frozen_weight = nn.Parameter(torch.ones(4, 4), requires_grad=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        detached_term = inputs @ self.detached_weight.detach()
        return self.active(inputs) + 0.0 * detached_term


def test_gradient_flow_probe_passes_healthy_helion_lm() -> None:
    """Requirement: M4 GradientFlowProbe — healthy HelionLM backward has is_healthy=True."""
    torch.manual_seed(42)
    model = _build_tiny_helion_lm(first_k_dense_layers=2)
    ce_loss = LOSSES.build({"type": "cross_entropy"})
    input_ids = torch.randint(0, 64, (2, 8), dtype=torch.long)
    labels = torch.randint(0, 64, (2, 8), dtype=torch.long)

    loss = ce_loss(model(input_ids)["logits"], labels)["loss"]
    loss.backward()

    report = GradientFlowProbe(strict=True).inspect(model)
    assert report["missing_grad_params"] == []
    assert report["is_healthy"] is True
    assert len(report["param_norms"]) > 0
    assert len(report["param_abs_means"]) == len(report["param_norms"])


def test_gradient_flow_probe_detects_detached_param_and_strict_raises() -> None:
    """Requirement: M4 GradientFlowProbe — detached param triggers missing_grad & strict error."""
    torch.manual_seed(42)
    broken = _BrokenGraphModule()
    broken(torch.randn(2, 4)).sum().backward()

    non_strict = GradientFlowProbe(strict=False).inspect(broken)
    assert "detached_weight" in non_strict["missing_grad_params"]
    assert "frozen_weight" not in non_strict["missing_grad_params"]
    assert non_strict["is_healthy"] is False

    with pytest.raises(GradientFlowError):
        GradientFlowProbe(strict=True).inspect(broken)


def test_z_loss_and_softcap_off_by_default_and_softcap_bounds_logits() -> None:
    """Requirement: §5 M3/M4 — z_loss & logit_softcap default off; softcap bounds logit max."""
    _ensure_nn_and_losses_registered()
    assert TrainConfig().z_loss_coeff == 0.0
    lm_sig = inspect.signature(MODELS.get("helion_lm").__init__).parameters
    assert lm_sig["logit_softcap"].default is None

    torch.manual_seed(42)
    softcap = 15.0
    base_cfg = {
        "type": "grouped_query_attention",
        "model_dim": 32,
        "num_heads": 4,
        "num_kv_heads": 2,
    }
    gqa_uncapped = LAYERS.build(base_cfg)
    gqa_capped = LAYERS.build({**base_cfg, "logit_softcap": softcap})
    gqa_capped.load_state_dict(gqa_uncapped.state_dict())

    huge_tokens = torch.randn(2, 8, 32) * 50.0
    assert float(gqa_uncapped(huge_tokens)["attention_logit_max"]) > softcap
    assert float(gqa_capped(huge_tokens)["attention_logit_max"]) <= softcap + 1e-5

    capped_lm = _build_tiny_helion_lm(logit_softcap=softcap)
    with torch.no_grad():
        for param in capped_lm.parameters():
            if param.ndim >= 2:
                param.mul_(12.0)
    lm_out = capped_lm(torch.randint(0, 64, (2, 8)))
    for layer_max in lm_out["diagnostics"]["attention_logit_max"]:
        assert float(layer_max) <= softcap + 1e-5


def test_z_loss_penalizes_large_output_logits_proportionally() -> None:
    """Requirement: §5 M3/M4 — ZLoss penalty equals coeff * mean(logsumexp(logits)^2) (rel=1e-5)."""
    _ensure_nn_and_losses_registered()
    blown_logits = torch.tensor([[[80.0, 0.0, -40.0], [60.0, 10.0, 0.0]]], dtype=torch.float32)
    expected_lse_sq = torch.logsumexp(blown_logits, dim=-1).pow(2).mean()

    z_loss_off = LOSSES.build({"type": "z_loss", "coeff": 0.0})(blown_logits)["loss"]
    z_loss_1x = LOSSES.build({"type": "z_loss", "coeff": 1e-4})(blown_logits)["loss"]
    z_loss_2x = LOSSES.build({"type": "z_loss", "coeff": 2e-4})(blown_logits)["loss"]
    assert float(z_loss_off) == pytest.approx(0.0, abs=1e-9)
    assert float(z_loss_1x) > 0.0
    assert float(z_loss_1x) == pytest.approx(float(1e-4 * expected_lse_sq), rel=1e-5)
    assert float(z_loss_2x) == pytest.approx(2.0 * float(z_loss_1x), rel=1e-5)


def test_gradient_flow_probe_ignores_unrouted_moe_experts() -> None:
    """Sparse MoE experts with zero routed tokens are reported without failing strict check."""

    class _SparseMoeStub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.active = nn.Linear(4, 4, bias=False)
            self.routed_experts = nn.ModuleList([nn.Linear(4, 4, bias=False)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.active(x)

    stub = _SparseMoeStub()
    stub(torch.randn(2, 4)).sum().backward()
    report = GradientFlowProbe(strict=True).inspect(stub)
    assert report["is_healthy"] is True
    assert "routed_experts.0.weight" in report["unrouted_expert_params"]
    assert "routed_experts.0.weight" in report["missing_grad_params"]
