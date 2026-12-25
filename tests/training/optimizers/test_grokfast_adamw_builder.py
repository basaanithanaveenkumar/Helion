"""Unit tests for GrokfastAdamWBuilder optimizer factory and YAML config integration."""

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

from helion.core.registry import OPTIMIZERS
from helion.training.engine.train_config import TrainConfig
from helion.training.optimizers.grokfast_adamw import GrokfastAdamW
from helion.training.optimizers.grokfast_adamw_builder import GrokfastAdamWBuilder


class _ToyModule(nn.Module):
    """Tiny module with 2D weights, 1D bias/norm scale, and a frozen parameter."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(8, 4, bias=True)
        self.norm_scale = nn.Parameter(torch.ones(4))
        self.frozen = nn.Parameter(torch.ones(4, 4), requires_grad=False)


def test_grokfast_adamw_registered_in_optimizers() -> None:
    """GrokfastAdamWBuilder is registered as 'grokfast_adamw' in OPTIMIZERS."""
    assert "grokfast_adamw" in OPTIMIZERS
    assert OPTIMIZERS.get("grokfast_adamw") is GrokfastAdamWBuilder


def test_grokfast_adamw_builder_partitions_decay_and_passes_hyperparams() -> None:
    """2D+ weights get weight decay; 1D params get 0.0; Grokfast hyperparams are forwarded."""
    builder = OPTIMIZERS.build(
        {
            "type": "grokfast_adamw",
            "lr": 3e-4,
            "weight_decay": 0.1,
            "grokfast_alpha": 0.92,
            "grokfast_lamb": 1.5,
        }
    )
    assert isinstance(builder, GrokfastAdamWBuilder)

    torch.manual_seed(42)
    model = _ToyModule()
    optimizer = builder.build(model)
    assert isinstance(optimizer, GrokfastAdamW)
    assert optimizer.grokfast_alpha == pytest.approx(0.92)
    assert optimizer.grokfast_lamb == pytest.approx(1.5)

    decay_ids: set[int] = set()
    no_decay_ids: set[int] = set()
    for group in optimizer.param_groups:
        assert group["lr"] == pytest.approx(3e-4)
        param_ids = {id(p) for p in group["params"]}
        if group["weight_decay"] > 0.0:
            assert group["weight_decay"] == pytest.approx(0.1)
            decay_ids.update(param_ids)
        else:
            no_decay_ids.update(param_ids)

    assert id(model.proj.weight) in decay_ids
    assert id(model.proj.bias) in no_decay_ids
    assert id(model.norm_scale) in no_decay_ids
    assert id(model.frozen) not in decay_ids | no_decay_ids


def test_grokfast_pretrain_config_validates_and_builds_optimizer() -> None:
    """helion_800m_bf16_grokfast.yaml validates with TrainConfig and builds GrokfastAdamW."""
    config_path = (
        Path(__file__).resolve().parents[3]
        / "configs/training/pretrain/helion_800m_bf16_grokfast.yaml"
    )
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg = TrainConfig.model_validate(raw["training"])
    assert cfg.precision == "bf16"
    assert cfg.pure_bf16 is False
    assert cfg.max_steps == 4500
    assert cfg.optimizer["type"] == "grokfast_adamw"

    builder = OPTIMIZERS.build(cfg.optimizer)
    assert isinstance(builder, GrokfastAdamWBuilder)
    optimizer = builder.build(_ToyModule())
    assert isinstance(optimizer, GrokfastAdamW)
    assert optimizer.grokfast_alpha == pytest.approx(0.98)
    assert optimizer.grokfast_lamb == pytest.approx(2.0)
