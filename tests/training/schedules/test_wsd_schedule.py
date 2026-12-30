"""Unit tests for ``WsdSchedule``."""

import math

import pytest
import torch
import torch.nn as nn
from loguru import logger

from helion.core.registry import SCHEDULES
from helion.training.optimizers.muon_8bit_builder import Muon8BitBuilder
from helion.training.optimizers.muon_builder import MuonBuilder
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


def test_step_preserves_multi_group_initial_lr_ratios_without_lr_scale() -> None:
    """Multi-group optimizer without lr_scale preserves each group's initial_lr ratio."""
    p1 = nn.Parameter(torch.ones(2))
    p2 = nn.Parameter(torch.ones(2))
    opt = torch.optim.SGD(
        [
            {"params": [p1], "lr": 1.0e-2},
            {"params": [p2], "lr": 2.0e-4},
        ]
    )
    sched = WsdSchedule(
        base_lr=1.0e-2,
        total_steps=100,
        warmup_steps=10,
        decay_fraction=0.2,
        min_lr_ratio=0.1,
    )
    for step in (0, 4, 9, 50, 90, 100):
        lr = sched.step(opt, step)
        scale = lr / sched.base_lr
        assert opt.param_groups[0]["lr"] == pytest.approx(1.0e-2 * scale)
        assert opt.param_groups[1]["lr"] == pytest.approx(2.0e-4 * scale)
        assert opt.param_groups[1]["lr"] / opt.param_groups[0]["lr"] == pytest.approx(0.02)


def test_step_single_group_without_lr_scale_or_initial_lr_sets_lr_directly() -> None:
    """Single-group optimizer without lr_scale or initial_lr sets group lr directly."""
    param = nn.Parameter(torch.ones(2))
    opt = torch.optim.SGD([{"params": [param], "lr": 0.123}])
    sched = WsdSchedule(base_lr=2.0e-3, total_steps=20, warmup_steps=4, decay_fraction=0.2)
    lr0 = sched.step(opt, 0)
    assert opt.param_groups[0]["lr"] == pytest.approx(lr0)
    assert "initial_lr" not in opt.param_groups[0]
    lr10 = sched.step(opt, 10)
    assert opt.param_groups[0]["lr"] == pytest.approx(lr10)


class _TinyMixedModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(8, 4)
        self.hidden = nn.Linear(4, 4, bias=True)
        self.lm_head = nn.Linear(4, 8, bias=False)


@pytest.mark.parametrize("builder_cls", [MuonBuilder, Muon8BitBuilder])
def test_wsd_preserves_muon_and_adamw_lr_ratio_across_warmup_and_plateau(
    builder_cls: type[MuonBuilder] | type[Muon8BitBuilder],
) -> None:
    """WsdSchedule preserves exact adamw_lr / lr ratio for MuonBuilder and Muon8BitBuilder."""
    muon_lr = 0.015
    adamw_lr = 0.0003
    expected_ratio = adamw_lr / muon_lr
    opt = builder_cls(lr=muon_lr, adamw_lr=adamw_lr).build(_TinyMixedModel())
    sched = WsdSchedule(base_lr=muon_lr, total_steps=None, warmup_steps=10)

    for step in (0, 1, 4, 9, 10, 50):
        lr = sched.step(opt, step)
        muon_groups = [g for g in opt.param_groups if g["use_muon"]]
        adamw_groups = [g for g in opt.param_groups if not g["use_muon"]]
        assert muon_groups and adamw_groups
        for g in muon_groups:
            assert g["lr"] == pytest.approx(lr)
        for g in adamw_groups:
            assert g["lr"] == pytest.approx(lr * expected_ratio)
            assert g["lr"] / muon_groups[0]["lr"] == pytest.approx(expected_ratio)


def test_warns_when_open_ended_without_explicit_warmup_steps() -> None:
    """Emits loguru WARNING when total_steps=None, warmup_steps=None, and warmup_fraction > 0."""
    records: list[tuple[str, str]] = []
    sink_id = logger.add(
        lambda msg: records.append((msg.record["level"].name, msg.record["message"])),
        level="WARNING",
    )
    try:
        WsdSchedule(base_lr=1.0e-3, total_steps=None, warmup_steps=None, warmup_fraction=0.01)
        assert any(
            lvl == "WARNING" and "warmup will be 0 steps" in msg for lvl, msg in records
        )

        records.clear()
        WsdSchedule(base_lr=1.0e-3, total_steps=None, warmup_steps=2000, warmup_fraction=0.01)
        assert not records
    finally:
        logger.remove(sink_id)
