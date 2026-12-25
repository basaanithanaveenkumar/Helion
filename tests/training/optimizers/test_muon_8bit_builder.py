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
