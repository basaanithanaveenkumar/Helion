"""Unit tests for AdamW8BitBuilder optimizer factory."""

import pytest
import torch
import torch.nn as nn

from helion.core.registry import OPTIMIZERS
from helion.training.optimizers.adamw_8bit import AdamW8Bit
from helion.training.optimizers.adamw_8bit_builder import AdamW8BitBuilder


class _ToyModule(nn.Module):
    """Tiny module with 2D weights, 1D bias/norm scale, and a frozen parameter."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(8, 4, bias=True)
        self.norm_scale = nn.Parameter(torch.ones(4))
        self.frozen = nn.Parameter(torch.ones(4, 4), requires_grad=False)


def test_adamw_8bit_builder_registry_and_decay_partition() -> None:
    """Registered as 'adamw_8bit'; splits 2D+ decayed and 1D no-decay params."""
    assert OPTIMIZERS.get("adamw_8bit") is AdamW8BitBuilder
    builder = OPTIMIZERS.build(
        {
            "type": "adamw_8bit",
            "lr": 3e-4,
            "weight_decay": 0.1,
            "block_size": 64,
            "use_kahan": True,
        }
    )

    torch.manual_seed(42)
    model = _ToyModule()
    optimizer = builder.build(model)
    assert isinstance(optimizer, AdamW8Bit)

    decay_ids: set[int] = set()
    no_decay_ids: set[int] = set()
    for group in optimizer.param_groups:
        assert group["lr"] == pytest.approx(3e-4, rel=1e-7)
        assert group["block_size"] == 64
        assert group["use_kahan"] is True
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
