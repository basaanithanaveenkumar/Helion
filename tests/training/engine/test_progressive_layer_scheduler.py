"""Unit and integration tests for ProgressiveLayerScheduler."""

import math
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from pydantic import ValidationError

from helion.data.loaders.pretrain_loader import PretrainLoader
from helion.training.engine.progressive_layer_config import ProgressiveLayerConfig
from helion.training.engine.progressive_layer_scheduler import ProgressiveLayerScheduler
from helion.training.engine.train_config import TrainConfig
from helion.training.engine.trainer import Trainer


class _TinyBlock(nn.Module):
    """Minimal atomic transformer block with norm, attn, ffn, and modulator."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.Linear(dim, dim, bias=False)
        self.ffn = nn.Linear(dim, dim, bias=False)
        self.elr_modulator = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.elr_modulator(self.ffn(self.attn(self.norm(x))))


class _TinyStackedModel(nn.Module):
    """Standard stacked nn.ModuleList model with optional tied embeddings."""

    def __init__(
        self, vocab_size: int = 16, dim: int = 8, num_layers: int = 4, tie_weights: bool = False
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList([_TinyBlock(dim) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.embed.weight

    def forward(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.embed(input_ids)
        for layer in self.layers:
            h = h + layer(h)
        return {"logits": self.lm_head(self.final_norm(h))}


class _TinyLoopCore(nn.Module):
    """Minimal looped core with shared ELR runner params and atomic blocks."""

    def __init__(self, dim: int = 8, num_blocks: int = 2) -> None:
        super().__init__()
        self.max_loops = 3
        self.loop_conditioner = nn.Linear(dim, dim, bias=False)
        self.entry_modulation = nn.Linear(dim, dim, bias=False)
        self.adaptive_delta = nn.Linear(dim, dim, bias=False)
        self.block = nn.ModuleList([_TinyBlock(dim) for _ in range(num_blocks)])


class _TinyLoopedModel(nn.Module):
    """Minimal ELR-style looped model with prelude, core, and coda."""

    def __init__(
        self, vocab_size: int = 16, dim: int = 8, counts: tuple[int, int, int] = (2, 2, 1)
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.prelude = nn.ModuleList([_TinyBlock(dim) for _ in range(counts[0])])
        self.core = _TinyLoopCore(dim, num_blocks=counts[1])
        self.coda = nn.ModuleList([_TinyBlock(dim) for _ in range(counts[2])])
        self.final_norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)


class _TinyTokenDataset(torch.utils.data.Dataset[dict[str, torch.Tensor]]):
    """In-memory token dataset for fast CPU Trainer integration testing."""

    def __init__(self, num_samples: int = 16, seq_len: int = 8, vocab_size: int = 16) -> None:
        gen = torch.Generator().manual_seed(42)
        self.tokens = torch.randint(0, vocab_size, (num_samples, seq_len), generator=gen)

    def __len__(self) -> int:
        return len(self.tokens)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.tokens[idx]
        return {"input_ids": s, "labels": s.clone(), "domain_id": torch.tensor(0, dtype=torch.long)}


def test_config_defaults_and_extra_forbid() -> None:
    """ProgressiveLayerConfig is disabled by default and forbids unknown fields."""
    cfg = ProgressiveLayerConfig()
    assert cfg.enabled is False and cfg.granularity == "auto"
    assert cfg.active_block_fraction == pytest.approx(0.10)
    assert cfg.upper_sample_fraction == pytest.approx(0.10)
    assert (
        cfg.steps_per_stage, cfg.sample_interval_steps, cfg.min_upper_sampled
    ) == (10000, 100, 1)
    with pytest.raises(ValidationError):
        ProgressiveLayerConfig(unknown_flag=True)  # type: ignore[call-arg]


def test_auto_and_macro_granularity_resolution() -> None:
    """Auto resolves to decoder_block on both looped & stacked; macro gives prelude/core/coda."""
    looped = _TinyLoopedModel()
    stacked = _TinyStackedModel(num_layers=4)

    sched_looped = ProgressiveLayerScheduler(looped, ProgressiveLayerConfig(enabled=True))
    assert sched_looped.granularity == "decoder_block"
    assert len(sched_looped.stages) == 5

    sched_stacked = ProgressiveLayerScheduler(stacked, ProgressiveLayerConfig(enabled=True))
    assert sched_stacked.granularity == "decoder_block"
    assert len(sched_stacked.stages) == 4

    sched_macro = ProgressiveLayerScheduler(
        looped, ProgressiveLayerConfig(enabled=True, granularity="macro")
    )
    assert sched_macro.granularity == "macro"
    assert [name for name, _ in sched_macro.stages] == ["prelude", "core", "coda"]


@pytest.mark.parametrize(
    ("num_blocks", "expected_active", "expected_upper"),
    [(10, 1, 1), (56, 6, 6)],
)
def test_10pct_plus_10pct_windows_and_atomic_freezing(
    num_blocks: int, expected_active: int, expected_upper: int
) -> None:
    """Default 10%+10% yields 1+1 on 10 blocks and 6+6 on 56 blocks with atomic grad clearing."""
    model = _TinyStackedModel(num_layers=num_blocks)
    cfg = ProgressiveLayerConfig(enabled=True, steps_per_stage=2, sample_interval_steps=1, seed=7)
    sched = ProgressiveLayerScheduler(model, cfg)
    assert sched.active_block_count == expected_active
    assert sched.stage_windows[0] == (0, expected_active)

    for p in sched.stages[0][1]:
        p.grad = torch.ones_like(p)
    s1 = sched.apply(step=1)
    assert len(s1["active_blocks"]) == expected_active
    assert len(s1["sampled_upper_stages"]) == expected_upper
    assert s1["trainable_block_count"] == expected_active + expected_upper
    for _, params in sched.stages:
        assert len({p.requires_grad for p in params}) == 1

    s3 = sched.apply(step=3)
    assert s3["active_idx"] == 1
    assert all((not p.requires_grad) and (p.grad is None) for p in sched.stages[0][1])


def test_shuffled_bag_equal_coverage_invariant() -> None:
    """Across full upper cycles (count=1 and count>1 deferred refills), max - min <= 1."""
    cfg_1 = ProgressiveLayerConfig(
        enabled=True, steps_per_stage=100, sample_interval_steps=1, seed=11
    )
    sched_1 = ProgressiveLayerScheduler(_TinyStackedModel(num_layers=10), cfg_1)
    counts_1: Counter[str] = Counter()
    for step in range(1, 19):
        counts_1.update(sched_1.apply(step=step)["sampled_upper_stages"])
    assert len(counts_1) == 9 and max(counts_1.values()) - min(counts_1.values()) <= 1

    # count=6 over 50 upper blocks triggers deferred refill collisions across 50 buckets.
    cfg_6 = ProgressiveLayerConfig(
        enabled=True, steps_per_stage=100, sample_interval_steps=1, seed=42
    )
    sched_6 = ProgressiveLayerScheduler(_TinyStackedModel(num_layers=56), cfg_6)
    counts_6: Counter[str] = Counter()
    for step in range(1, 51):
        counts_6.update(sched_6.apply(step=step)["sampled_upper_stages"])
    assert len(counts_6) == 50 and max(counts_6.values()) - min(counts_6.values()) <= 1


def test_shared_elr_runner_coupling_on_and_off() -> None:
    """Shared ELR runner params are trainable iff any core block is active or sampled."""
    model = _TinyLoopedModel(counts=(2, 2, 2))
    cfg = ProgressiveLayerConfig(
        enabled=True, active_blocks=2, upper_sample_fraction=0.0,
        min_upper_sampled=0, steps_per_stage=2,
    )
    sched = ProgressiveLayerScheduler(model, cfg)
    runner = [
        model.core.loop_conditioner.weight,
        model.core.entry_modulation.weight,
        model.core.adaptive_delta.weight,
    ]

    sched.apply(step=1)  # Prelude active (0, 1), no core sampled -> runner frozen.
    assert all(not p.requires_grad for p in runner)

    sched.apply(step=3)  # Core active (2, 3) -> runner trainable.
    assert all(p.requires_grad for p in runner)

    sched.apply(step=5)  # Coda active (4, 5) -> runner frozen again.
    assert all(not p.requires_grad for p in runner)


def test_state_dict_round_trip_preserves_upper_bag_and_rng() -> None:
    """state_dict / load_state_dict restores upper_bag and RNG for identical future sampling."""
    cfg = ProgressiveLayerConfig(enabled=True, steps_per_stage=50, sample_interval_steps=1, seed=99)
    sched_a = ProgressiveLayerScheduler(_TinyStackedModel(num_layers=10), cfg)
    sched_a.apply(step=1)
    sched_a.apply(step=2)
    saved = sched_a.state_dict()
    assert "upper_bag" in saved

    sched_b = ProgressiveLayerScheduler(_TinyStackedModel(num_layers=10), cfg)
    sched_b.load_state_dict(saved)
    for step in range(3, 8):
        out_a = sched_a.apply(step=step)["sampled_upper_stages"]
        out_b = sched_b.apply(step=step)["sampled_upper_stages"]
        assert out_a == out_b


@pytest.mark.parametrize(
    ("f_emb", "f_head", "expected"),
    [(False, False, True), (True, False, True), (False, True, True), (True, True, False)],
)
def test_tied_embedding_head_policy_and_invalid_step(
    f_emb: bool, f_head: bool, expected: bool
) -> None:
    """Tied embed/head stays trainable unless both freeze flags are True; step < 1 raises."""
    model = _TinyStackedModel(num_layers=2, tie_weights=True)
    cfg = ProgressiveLayerConfig(enabled=True, freeze_embeddings=f_emb, freeze_head=f_head)
    sched = ProgressiveLayerScheduler(model, cfg)
    sched.apply(step=1)
    assert model.embed.weight.requires_grad is expected
    assert model.lm_head.weight.requires_grad is expected
    with pytest.raises(ValueError, match="step must be >= 1"):
        sched.apply(step=0)


def test_trainer_integration_progressive_layer_training_cpu(tmp_path: Path) -> None:
    """Trainer runs 4 CPU steps with progressive_layer_training and strict_grad_flow=True."""
    torch.manual_seed(42)
    model = _TinyStackedModel(vocab_size=16, dim=8, num_layers=3)
    ds = _TinyTokenDataset(num_samples=16, seq_len=8, vocab_size=16)
    loader = PretrainLoader(ds, batch_size=2, seed=42)
    cfg_kwargs: dict[str, Any] = {
        "precision": "fp32", "batch_size": 2, "seq_len": 8, "max_steps": 4,
        "eval_every_steps": 100, "save_every_steps": 100, "strict_grad_flow": True,
        "output_dir": str(tmp_path / "prog_run"), "seed": 42,
        "progressive_layer_training": {
            "enabled": True, "steps_per_stage": 2, "sample_interval_steps": 1, "seed": 42,
        },
    }
    trainer = Trainer(TrainConfig(**cfg_kwargs), model, loader, device="cpu")
    result = trainer.train()
    assert result["final_step"] == 4
    assert all(math.isfinite(float(loss)) for loss in result["loss_history"])
    assert trainer.progressive_scheduler is not None
    assert trainer.progressive_scheduler.active_idx == 1
