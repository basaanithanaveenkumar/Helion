"""Unit and integration tests for ProgressiveLayerScheduler."""

import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from helion.data.loaders.pretrain_loader import PretrainLoader
from helion.training.engine.progressive_layer_config import ProgressiveLayerConfig
from helion.training.engine.progressive_layer_scheduler import ProgressiveLayerScheduler
from helion.training.engine.train_config import TrainConfig
from helion.training.engine.trainer import Trainer


class _TinyBlock(nn.Module):
    """Minimal atomic transformer-like block with two sublayers."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.attn = nn.Linear(dim, dim, bias=False)
        self.ffn = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn(self.attn(x))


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
    """Minimal looped core with max_loops and exec_order of atomic blocks."""

    def __init__(self, dim: int = 8, num_blocks: int = 2) -> None:
        super().__init__()
        self.max_loops = 3
        self.exec_order = [f"block_{i}" for i in range(num_blocks)]
        for name in self.exec_order:
            setattr(self, name, _TinyBlock(dim))


class _TinyLoopedModel(nn.Module):
    """Minimal ELR-style looped model with prelude, core, and coda."""

    def __init__(self, vocab_size: int = 16, dim: int = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.prelude = nn.ModuleList([_TinyBlock(dim), _TinyBlock(dim)])
        self.core = _TinyLoopCore(dim, num_blocks=2)
        self.coda = nn.ModuleList([_TinyBlock(dim)])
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
        seq = self.tokens[idx]
        return {
            "input_ids": seq,
            "labels": seq.clone(),
            "domain_id": torch.tensor(0, dtype=torch.long),
        }


def test_auto_granularity_resolution() -> None:
    """Auto granularity resolves to macro on looped models and layer on stacked models."""
    looped = _TinyLoopedModel()
    stacked = _TinyStackedModel(num_layers=4)

    sched_looped = ProgressiveLayerScheduler(looped, ProgressiveLayerConfig(enabled=True))
    assert sched_looped.granularity == "macro"
    assert [name for name, _ in sched_looped.stages] == ["prelude", "core", "coda"]

    sched_stacked = ProgressiveLayerScheduler(stacked, ProgressiveLayerConfig(enabled=True))
    assert sched_stacked.granularity == "layer"
    assert [name for name, _ in sched_stacked.stages] == [f"layers.{i}" for i in range(4)]


def test_explicit_layer_granularity_on_looped_model_is_atomic() -> None:
    """Explicit granularity='layer' expands whole atomic blocks with no partial-block freezing."""
    model = _TinyLoopedModel()
    cfg = ProgressiveLayerConfig(
        enabled=True,
        granularity="layer",
        steps_per_stage=2,
        upper_sample_fraction=0.0,
        min_upper_sampled=0,
        seed=7,
    )
    sched = ProgressiveLayerScheduler(model, cfg)
    assert sched.granularity == "layer"
    assert [name for name, _ in sched.stages] == [
        "prelude.0",
        "prelude.1",
        "core.block_0",
        "core.block_1",
        "coda.0",
    ]

    sched.apply(step=1)
    # Every atomic block must be either completely trainable or completely frozen.
    for _, params in sched.stages:
        flags = {p.requires_grad for p in params}
        assert len(flags) == 1


def test_step_progression_freezing_and_sampling_intervals() -> None:
    """Stage 0 trains then permanently freezes; upper sampling respects sample_interval_steps."""
    model = _TinyStackedModel(num_layers=6)
    cfg = ProgressiveLayerConfig(
        enabled=True,
        granularity="layer",
        steps_per_stage=4,
        upper_sample_fraction=0.4,
        sample_interval_steps=2,
        min_upper_sampled=1,
        seed=123,
    )
    sched = ProgressiveLayerScheduler(model, cfg)

    # Seed a dummy grad on stage 0 to verify freezing clears p.grad to None.
    for p in sched.stages[0][1]:
        p.grad = torch.ones_like(p)

    # Steps 1 and 2 share sample bucket 0 -> identical sampled_upper set.
    s1 = sched.apply(step=1)
    s2 = sched.apply(step=2)
    assert s1["active_idx"] == 0
    assert s2["active_idx"] == 0
    assert len(s1["sampled_upper_stages"]) == 2  # ceil(5 * 0.4) = 2
    assert s1["sampled_upper_stages"] == s2["sampled_upper_stages"]
    assert all(p.requires_grad for p in sched.stages[0][1])

    # Step 3 enters sample bucket 1 -> stays on stage 0, resamples upper set.
    s3 = sched.apply(step=3)
    assert s3["active_idx"] == 0
    assert sched.last_sample_bucket == 1
    assert len(s3["sampled_upper_stages"]) == 2

    # Step 5 advances to stage 1 -> stage 0 permanently frozen and grads cleared.
    s5 = sched.apply(step=5)
    assert s5["active_idx"] == 1
    assert s5["frozen_stages"] == ["layers.0"]
    assert all((not p.requires_grad) and (p.grad is None) for p in sched.stages[0][1])
    assert all(p.requires_grad for p in sched.stages[1][1])

    # After all stages advance (step 100), earlier stages stay frozen, last stage trainable.
    s_last = sched.apply(step=100)
    assert s_last["active_idx"] == 5
    assert s_last["sampled_upper_stages"] == []
    for idx in range(5):
        assert all(not p.requires_grad for p in sched.stages[idx][1])
    assert all(p.requires_grad for p in sched.stages[5][1])


def test_zero_upper_sampling() -> None:
    """upper_sample_fraction=0.0 with min_upper_sampled=0 samples zero upper stages."""
    model = _TinyStackedModel(num_layers=4)
    cfg = ProgressiveLayerConfig(
        enabled=True,
        steps_per_stage=3,
        upper_sample_fraction=0.0,
        min_upper_sampled=0,
        seed=0,
    )
    sched = ProgressiveLayerScheduler(model, cfg)
    status = sched.apply(step=1)
    assert status["sampled_upper_stages"] == []
    assert all(p.requires_grad for p in sched.stages[0][1])
    for idx in range(1, 4):
        assert all(not p.requires_grad for p in sched.stages[idx][1])


@pytest.mark.parametrize(
    ("freeze_embeddings", "freeze_head", "expected_trainable"),
    [
        (False, False, True),
        (True, False, True),
        (False, True, True),
        (True, True, False),
    ],
)
def test_tied_embedding_head_policy(
    freeze_embeddings: bool, freeze_head: bool, expected_trainable: bool
) -> None:
    """Tied embed/lm_head weight stays trainable unless both freeze flags are True."""
    model = _TinyStackedModel(num_layers=2, tie_weights=True)
    cfg = ProgressiveLayerConfig(
        enabled=True,
        freeze_embeddings=freeze_embeddings,
        freeze_head=freeze_head,
    )
    sched = ProgressiveLayerScheduler(model, cfg)
    sched.apply(step=1)
    assert model.embed.weight.requires_grad is expected_trainable
    assert model.lm_head.weight.requires_grad is expected_trainable


def test_state_dict_round_trip_preserves_rng_and_schedule() -> None:
    """state_dict / load_state_dict restores exact state and next sampled upper set."""
    model_a = _TinyStackedModel(num_layers=8)
    model_b = _TinyStackedModel(num_layers=8)
    cfg = ProgressiveLayerConfig(
        enabled=True,
        steps_per_stage=10,
        upper_sample_fraction=0.3,
        sample_interval_steps=2,
        min_upper_sampled=1,
        seed=99,
    )
    sched_a = ProgressiveLayerScheduler(model_a, cfg)
    sched_a.apply(step=1)
    sched_a.apply(step=3)
    saved = sched_a.state_dict()

    sched_b = ProgressiveLayerScheduler(model_b, cfg)
    sched_b.load_state_dict(saved)
    assert sched_b.active_idx == sched_a.active_idx
    assert sched_b.sampled_upper == sched_a.sampled_upper
    assert sched_b.last_sample_bucket == sched_a.last_sample_bucket

    # Next sampling bucket must produce the exact same sampled upper stages.
    next_a = sched_a.apply(step=5)
    next_b = sched_b.apply(step=5)
    assert next_a["sampled_upper_stages"] == next_b["sampled_upper_stages"]


def test_invalid_step_raises_value_error() -> None:
    """apply(step) raises ValueError when step < 1."""
    model = _TinyStackedModel(num_layers=2)
    sched = ProgressiveLayerScheduler(model, ProgressiveLayerConfig(enabled=True))
    with pytest.raises(ValueError, match="step must be >= 1"):
        sched.apply(step=0)
    with pytest.raises(ValueError, match="step must be >= 1"):
        sched.apply(step=-3)


def test_trainer_integration_progressive_layer_training_cpu(tmp_path: Path) -> None:
    """Trainer runs 4 CPU steps with progressive_layer_training and strict_grad_flow=True."""
    torch.manual_seed(42)
    model = _TinyStackedModel(vocab_size=16, dim=8, num_layers=3)
    loader = PretrainLoader(
        _TinyTokenDataset(num_samples=16, seq_len=8, vocab_size=16),
        batch_size=2,
        seed=42,
    )
    cfg_kwargs: dict[str, Any] = {
        "precision": "fp32",
        "batch_size": 2,
        "seq_len": 8,
        "max_steps": 4,
        "eval_every_steps": 100,
        "save_every_steps": 100,
        "strict_grad_flow": True,
        "output_dir": str(tmp_path / "prog_run"),
        "seed": 42,
        "progressive_layer_training": {
            "enabled": True,
            "granularity": "layer",
            "steps_per_stage": 2,
            "upper_sample_fraction": 0.5,
            "sample_interval_steps": 1,
            "min_upper_sampled": 1,
            "seed": 42,
        },
    }
    trainer = Trainer(TrainConfig(**cfg_kwargs), model, loader, device="cpu")
    result = trainer.train()
    assert result["final_step"] == 4
    assert len(result["loss_history"]) == 4
    assert all(math.isfinite(float(loss)) for loss in result["loss_history"])
    assert trainer.progressive_scheduler is not None
    assert trainer.progressive_scheduler.active_idx == 1
