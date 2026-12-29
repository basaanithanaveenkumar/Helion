"""Tests for phase_marker loop scheduling in StepRunner and TrainConfig validation."""

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from helion.training.engine.step_runner import StepRunner
from helion.training.engine.train_config import TrainConfig
from helion.training.schedules.warmup_cosine import WarmupCosine


class _LoopedDummy(nn.Module):
    def __init__(self, max_loops: int = 4) -> None:
        super().__init__()
        self.max_loops = max_loops
        self.weight = nn.Parameter(torch.ones(1))


def test_train_config_rejects_init_from_and_resume_from_together() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        TrainConfig(init_from="a.pt", resume_from="b.pt")


def test_phase_marker_stays_k1_until_marker_then_samples_all_loops(tmp_path: Path) -> None:
    cfg = TrainConfig(
        max_steps=None,
        num_epochs=1,
        train_cache_dir=str(tmp_path),
        use_mixed_depth_loops=True,
        mixed_depth_mode="phase_marker",
        mixed_depth_k1_override_fraction=0.1,
        seed=7,
    )
    model = _LoopedDummy(max_loops=4)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sched = WarmupCosine(base_lr=0.01, total_steps=None, warmup_fraction=0.0, min_lr_ratio=1.0)
    runner = StepRunner(
        cfg, model, opt, sched, torch.device("cpu"), {}, num_params=1, total_steps=None
    )

    assert all(runner._select_num_loops(s) == 1 for s in range(1, 20))

    (tmp_path / "phase1.done").write_text("done\n", encoding="utf-8")
    sampled = {runner._select_num_loops(s) for s in range(20, 120)}
    assert sampled == {1, 2, 3, 4}


def test_fixed_num_loops_pins_k_and_validates_configs() -> None:
    import yaml

    cfg = TrainConfig(
        max_steps=10,
        use_mixed_depth_loops=True,
        fixed_num_loops=4,
        mixed_depth_k1_override_fraction=0.0,
    )
    model = _LoopedDummy(max_loops=4)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sched = WarmupCosine(base_lr=0.01, total_steps=10, warmup_fraction=0.0, min_lr_ratio=1.0)
    runner = StepRunner(cfg, model, opt, sched, torch.device("cpu"), {}, num_params=1)
    assert all(runner._select_num_loops(s) == 4 for s in range(1, 20))

    for path in (
        "configs/training/pretrain/helion_8b_looped/k4.yaml",
        "configs/training/pretrain/helion_700m_looped/k4.yaml",
    ):
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        loaded = TrainConfig(**raw["training"])
        assert loaded.fixed_num_loops == 4
        assert loaded.mixed_depth_k1_override_fraction == 0.0
        assert loaded.output_dir.startswith("outputs/runs/pretrain/")
