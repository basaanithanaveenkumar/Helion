"""Unit tests for ``WsdSchedule``."""

import math

import pytest
import torch

from helion.core.registry import SCHEDULES
from helion.training.schedules.wsd_schedule import WsdSchedule


def test_registered_in_schedules_registry() -> None:
    assert "wsd" in SCHEDULES


@pytest.mark.parametrize("decay_type", ["minus_sqrt", "linear", "cosine"])
def test_warmup_plateau_and_decay_endpoints(decay_type: str) -> None:
    sched = WsdSchedule(
        base_lr=1.0e-3,
        total_steps=100,
        warmup_steps=10,
        decay_fraction=0.2,
        min_lr_ratio=0.01,
        decay_type=decay_type,  # type: ignore[arg-type]
    )
    assert sched.get_lr(0) == pytest.approx(1.0e-4)
    assert sched.get_lr(9) == pytest.approx(1.0e-3)
    assert sched.get_lr(50) == pytest.approx(1.0e-3)
    assert sched.get_lr(80) == pytest.approx(1.0e-3)
    mid = sched.get_lr(90)
    assert 1.0e-5 < mid < 1.0e-3
    assert sched.get_lr(100) == pytest.approx(1.0e-5)
    if decay_type == "minus_sqrt":
        expected_mid = 1.0e-5 + (1.0e-3 - 1.0e-5) * (1.0 - math.sqrt(0.5))
        assert mid == pytest.approx(expected_mid)


def test_open_ended_plateau_and_cooldown_round_trip() -> None:
    param = torch.nn.Parameter(torch.ones(2))
    opt = torch.optim.AdamW([{"params": [param], "lr": 1.0, "lr_scale": 0.5}])
    sched = WsdSchedule(base_lr=2.0e-4, total_steps=None, warmup_steps=5, min_lr_ratio=0.01)
    assert sched.get_lr(1000) == pytest.approx(2.0e-4)
    sched.start_cooldown(step=1000, cooldown_steps=100)
    lr = sched.step(opt, 1025)
    assert 2.0e-6 < lr < 2.0e-4
    assert opt.param_groups[0]["lr"] == pytest.approx(lr * 0.5)
    state = sched.state_dict()
    restored = WsdSchedule(base_lr=2.0e-4, total_steps=None)
    restored.load_state_dict(state)
    assert restored.cooldown_start == 1000
    assert restored.cooldown_steps == 100
    assert restored.get_lr(1100) == pytest.approx(2.0e-6)
