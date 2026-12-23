"""Unit tests for CheckpointManager (docs/specs/llm_pretrain.md §4 & §5 M4)."""

from pathlib import Path

import pytest
import torch

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.training.checkpointing.checkpoint_manager import CheckpointManager


def test_checkpoint_manager_save_step_latest_and_load(tmp_path: Path) -> None:
    """Requirement: M4 CheckpointManager — writes step_XXXXXXX.pt, latest.pt, resolved_config."""
    ckpt_dir = tmp_path / "ckpts"
    manager = CheckpointManager(ckpt_dir)
    assert manager.latest_path() is None

    state = {"step": 150, "weights": {"w": torch.tensor([1.0, 2.0])}}
    saved_path = manager.save_step(step=150, state=state, resolved_config={"lr": 1e-3})

    assert saved_path == ckpt_dir / "step_0000150.pt"
    assert saved_path.is_file()
    assert (ckpt_dir / "latest.pt").is_file()
    assert (ckpt_dir / "resolved_config.yaml").is_file()
    assert manager.latest_path() == ckpt_dir / "latest.pt"

    loaded = manager.load(manager.latest_path() or saved_path)
    assert loaded["step"] == 150
    assert torch.allclose(loaded["weights"]["w"], torch.tensor([1.0, 2.0]))


def test_checkpoint_manager_update_best_min_and_max(tmp_path: Path) -> None:
    """Requirement: M4 CheckpointManager — saves best_<sanitized>.pt on min/max improvements."""
    ckpt_dir = tmp_path / "best_ckpts"
    manager = CheckpointManager(
        ckpt_dir,
        best_metrics={
            "val/loss": "min",
            "val/accuracy": "max",
            "val/domain_loss/code": "min",
        },
    )

    first_saved = manager.update_best(
        {"val/loss": 2.5, "val/accuracy": 0.4, "val/domain_loss/code": 3.0},
        step=10,
        state={"step": 10},
    )
    assert len(first_saved) == 3
    assert all(path.is_file() and path.name.startswith("best_") for path in first_saved)

    # Loss worsens (2.8 > 2.5), accuracy improves (0.6 > 0.4).
    second_saved = manager.update_best(
        {"val/loss": 2.8, "val/accuracy": 0.6},
        step=20,
        state={"step": 20},
    )
    assert len(second_saved) == 1
    assert manager.load(second_saved[0])["step"] == 20

    # Equal accuracy (0.6 == 0.6) does not overwrite; improved loss (2.1 < 2.5) does.
    third_saved = manager.update_best(
        {"val/loss": 2.1, "val/accuracy": 0.6},
        step=30,
        state={"step": 30},
    )
    assert len(third_saved) == 1
    assert manager.load(third_saved[0])["step"] == 30


def test_checkpoint_manager_rejects_invalid_mode(tmp_path: Path) -> None:
    """Requirement: M4 CheckpointManager — rejects tracking modes other than min or max."""
    with pytest.raises((ValueError, ConfigSchemaError)):
        CheckpointManager(tmp_path, best_metrics={"val/loss": "median"})
