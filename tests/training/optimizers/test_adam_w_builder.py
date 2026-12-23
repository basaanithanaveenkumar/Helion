"""Unit tests for AdamWBuilder optimizer factory (docs/specs/llm_pretrain.md §5 M4)."""

import pytest
import torch
import torch.nn as nn

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.registry import OPTIMIZERS
from helion.training.optimizers.adam_w_builder import AdamWBuilder


class _ToyModule(nn.Module):
    """Tiny module with 2D weights, 1D bias/norm scale, and a frozen parameter."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(8, 4, bias=True)
        self.norm_scale = nn.Parameter(torch.ones(4))
        self.frozen = nn.Parameter(torch.ones(4, 4), requires_grad=False)


def test_adamw_builder_registry_and_decay_partition() -> None:
    """Requirement: M4 AdamWBuilder — registered as 'adamw'; decays only 2D+ trainable params."""
    assert OPTIMIZERS.get("adamw") is AdamWBuilder
    builder = OPTIMIZERS.build({"type": "adamw", "lr": 3e-4, "weight_decay": 0.1})

    torch.manual_seed(42)
    model = _ToyModule()
    optimizer = builder.build(model)

    decay_ids: set[int] = set()
    no_decay_ids: set[int] = set()
    for group in optimizer.param_groups:
        assert group["lr"] == pytest.approx(3e-4, rel=1e-7)
        param_ids = {id(p) for p in group["params"]}
        if group["weight_decay"] > 0.0:
            assert group["weight_decay"] == pytest.approx(0.1, rel=1e-7)
            decay_ids.update(param_ids)
        else:
            no_decay_ids.update(param_ids)

    assert id(model.proj.weight) in decay_ids
    assert id(model.proj.bias) in no_decay_ids
    assert id(model.norm_scale) in no_decay_ids
    assert id(model.frozen) not in decay_ids
    assert id(model.frozen) not in no_decay_ids


def test_adamw_builder_invalid_hyperparameters() -> None:
    """Requirement: M4 AdamWBuilder — rejects non-positive lr or negative weight_decay."""
    with pytest.raises((ValueError, ConfigSchemaError)):
        AdamWBuilder(lr=0.0)
    with pytest.raises((ValueError, ConfigSchemaError)):
        AdamWBuilder(weight_decay=-0.01)
