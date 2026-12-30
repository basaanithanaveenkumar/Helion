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


def test_checkpoint_manager_save_step_single_torch_save_and_hardlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """save_step calls torch.save once, hardlinks latest.pt, and survives unlinking step file."""
    import os

    save_calls = 0
    orig_save = torch.save

    def _counting_save(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal save_calls
        save_calls += 1
        return orig_save(*args, **kwargs)

    monkeypatch.setattr(torch, "save", _counting_save)

    ckpt_dir = tmp_path / "ckpts"
    manager = CheckpointManager(ckpt_dir)
    step_path = manager.save_step(step=42, state={"step": 42, "v": torch.tensor([3.0])})
    latest_path = ckpt_dir / "latest.pt"

    assert save_calls == 1
    assert os.stat(step_path).st_ino == os.stat(latest_path).st_ino

    step_path.unlink()
    assert latest_path.is_file()
    loaded = manager.load(latest_path)
    assert loaded["step"] == 42
    assert torch.allclose(loaded["v"], torch.tensor([3.0]))


def test_checkpoint_manager_save_step_falls_back_when_os_link_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If os.link raises OSError, save_step falls back cleanly and writes a valid latest.pt."""
    import os

    def _failing_link(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        raise OSError("hardlinks unsupported")

    monkeypatch.setattr(os, "link", _failing_link)

    ckpt_dir = tmp_path / "ckpts_fallback"
    manager = CheckpointManager(ckpt_dir)
    step_path = manager.save_step(step=7, state={"step": 7, "v": torch.tensor([9.0])})
    latest_path = ckpt_dir / "latest.pt"

    assert step_path.is_file()
    assert latest_path.is_file()
    loaded = manager.load(latest_path)
    assert loaded["step"] == 7
    assert torch.allclose(loaded["v"], torch.tensor([9.0]))


def test_checkpoint_manager_update_best_single_save_and_hardlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multiple metrics improving on the same step serialize once and hardlink siblings."""
    import os

    save_calls = 0
    orig_save = torch.save

    def _counting_save(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal save_calls
        save_calls += 1
        return orig_save(*args, **kwargs)

    monkeypatch.setattr(torch, "save", _counting_save)

    manager = CheckpointManager(
        tmp_path / "best_link",
        best_metrics={"val/loss": "min", "val/perplexity": "min", "val/bits_per_byte": "min"},
    )
    saved = manager.update_best(
        {"val/loss": 2.0, "val/perplexity": 7.389, "val/bits_per_byte": 0.9},
        step=100,
        state={"step": 100, "v": torch.tensor([1.0])},
    )
    assert len(saved) == 3
    assert save_calls == 1
    inodes = {os.stat(p).st_ino for p in saved}
    assert len(inodes) == 1
    assert manager.load(saved[0])["best_values"] == {
        "val/loss": 2.0,
        "val/perplexity": 7.389,
        "val/bits_per_byte": 0.9,
    }
