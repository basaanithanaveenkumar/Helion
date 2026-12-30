"""Unit tests for Muon8BitBuilder optimizer factory and YAML config integration."""

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

from helion.core.registry import OPTIMIZERS
from helion.training.engine.train_config import TrainConfig
from helion.training.optimizers.muon_8bit import Muon8Bit
from helion.training.optimizers.muon_8bit_builder import Muon8BitBuilder


class _ToyLM(nn.Module):
    """Tiny model with embeddings, hidden 2D weights, LM head, 1D norm/bias, and frozen param."""

    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(16, 8)
        self.hidden = nn.Linear(8, 8, bias=True)
        self.norm = nn.LayerNorm(8)
        self.lm_head = nn.Linear(8, 16, bias=False)
        self.frozen = nn.Parameter(torch.ones(4, 4), requires_grad=False)


def test_muon_8bit_builder_registered_in_optimizers() -> None:
    """Muon8BitBuilder is registered as 'muon_8bit' and instantiable via OPTIMIZERS.build."""
    assert "muon_8bit" in OPTIMIZERS
    assert OPTIMIZERS.get("muon_8bit") is Muon8BitBuilder
    builder = OPTIMIZERS.build(
        {
            "type": "muon_8bit",
            "lr": 0.02,
            "adamw_lr": 3e-4,
            "block_size": 128,
            "use_kahan": True,
        }
    )
    assert isinstance(builder, Muon8BitBuilder)
    assert builder.lr == pytest.approx(0.02)
    assert builder.adamw_lr == pytest.approx(3e-4)
    assert builder.block_size == 128
    assert builder.use_kahan is True


def test_muon_8bit_builder_partitions_hidden_embeds_heads_and_1d() -> None:
    """Hidden 2D+ weights use Muon; embeds/heads use AdamW decay; 1D params use AdamW no-decay."""
    model = _ToyLM()
    builder = Muon8BitBuilder(lr=0.02, adamw_lr=3e-4, weight_decay=0.05, block_size=64)
    opt = builder.build(model)
    assert isinstance(opt, Muon8Bit)
    assert len(opt.param_groups) == 3

    muon_group, decay_group, nodecay_group = opt.param_groups
    assert muon_group["use_muon"] is True
    assert muon_group["lr"] == pytest.approx(0.02)
    assert muon_group["block_size"] == 64

    assert decay_group["use_muon"] is False
    assert decay_group["lr"] == pytest.approx(3e-4)
    assert decay_group["weight_decay"] == pytest.approx(0.05)

    assert nodecay_group["use_muon"] is False
    assert nodecay_group["lr"] == pytest.approx(3e-4)
    assert nodecay_group["weight_decay"] == pytest.approx(0.0)

    muon_ids = {id(p) for p in muon_group["params"]}
    decay_ids = {id(p) for p in decay_group["params"]}
    nodecay_ids = {id(p) for p in nodecay_group["params"]}

    assert id(model.hidden.weight) in muon_ids
    assert id(model.embed_tokens.weight) in decay_ids
    assert id(model.lm_head.weight) in decay_ids
    assert id(model.hidden.bias) in nodecay_ids
    assert id(model.norm.weight) in nodecay_ids
    assert id(model.norm.bias) in nodecay_ids
    assert id(model.frozen) not in muon_ids | decay_ids | nodecay_ids


def test_muon_8bit_pretrain_config_loads_and_builds_optimizer() -> None:
    """helion_800m_bf16_muon8bit.yaml validates with TrainConfig and builds Muon8Bit."""
    config_path = (
        Path(__file__).resolve().parents[3]
        / "configs/training/pretrain/helion_800m_bf16_muon8bit.yaml"
    )
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg = TrainConfig.model_validate(raw["training"])
    assert cfg.optimizer["type"] == "muon_8bit"

    builder = OPTIMIZERS.build(cfg.optimizer)
    assert isinstance(builder, Muon8BitBuilder)
    optimizer = builder.build(_ToyLM())
    assert isinstance(optimizer, Muon8Bit)


def test_muon_8bit_builder_routes_elr_and_router_to_adamw() -> None:
    """ELR and MoE router 2D weights route to AdamW decay; attention/FFN/experts use Muon8Bit."""
    adamw_names = [
        "loop_conditioner.net.0.weight",
        "entry_modulation.scale.weight",
        "adaptive_delta.exit_gate.weight",
        "adaptive_delta.w_beta.weight",
        "elr_modulator.sublayers.self_attn_1.scale.weight",
        "attn_cond.down.weight",
        "ffn_cond.up.weight",
        "router.gate.weight",
    ]
    muon_names = [
        "self_attn.query_projection.weight",
        "self_attn.output_gate.weight",
        "ffn.gate.weight",
        "routed_experts.0.up.weight",
        "shared_experts.down.weight",
    ]
    root = nn.Module()
    for full_name in adamw_names + muon_names:
        parts = full_name.split(".")
        curr = root
        for part in parts[:-1]:
            if not hasattr(curr, part):
                curr.add_module(part, nn.Module())
            curr = getattr(curr, part)
        curr.register_parameter(parts[-1], nn.Parameter(torch.randn(4, 4)))

    opt = Muon8BitBuilder(lr=0.02, adamw_lr=3e-4, weight_decay=0.05).build(root)
    muon_ids = {id(p) for g in opt.param_groups if g["use_muon"] for p in g["params"]}
    adamw_decay_ids = {
        id(p)
        for g in opt.param_groups
        if not g["use_muon"] and g["weight_decay"] > 0.0
        for p in g["params"]
    }
    named = dict(root.named_parameters())
    for name in adamw_names:
        assert id(named[name]) in adamw_decay_ids, name
        assert id(named[name]) not in muon_ids, name
    for name in muon_names:
        assert id(named[name]) in muon_ids, name
        assert id(named[name]) not in adamw_decay_ids, name


def test_muon_8bit_builder_sets_lr_scale_on_all_groups() -> None:
    """Muon group gets lr_scale=1.0; AdamW decay and no-decay groups get adamw_lr / lr."""
    model = _ToyLM()
    lr = 0.015
    adamw_lr = 3e-4
    expected_adamw_scale = adamw_lr / lr
    opt = Muon8BitBuilder(lr=lr, adamw_lr=adamw_lr, weight_decay=0.05).build(model)
    assert len(opt.param_groups) == 3

    muon_group, decay_group, nodecay_group = opt.param_groups
    assert muon_group["use_muon"] is True
    assert muon_group["lr_scale"] == pytest.approx(1.0)
    assert decay_group["use_muon"] is False
    assert decay_group["lr_scale"] == pytest.approx(expected_adamw_scale)
    assert nodecay_group["use_muon"] is False
    assert nodecay_group["lr_scale"] == pytest.approx(expected_adamw_scale)
