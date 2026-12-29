"""Tests for HfCheckpointPuller missing repo_id and allow_patterns."""

from pathlib import Path

from helion.training.checkpointing.hf_checkpoint_puller import HfCheckpointPuller
from helion.training.engine.hf_sync_config import HfSyncConfig


def test_hf_sync_config_includes_dataloader_state() -> None:
    cfg = HfSyncConfig()
    assert "dataloader_state.json" in cfg.allow_patterns
    assert "latest.pt" in cfg.allow_patterns
    assert "tb/**" in cfg.allow_patterns


def test_hf_checkpoint_puller_skips_when_repo_id_unset(tmp_path: Path) -> None:
    puller = HfCheckpointPuller(tmp_path / "run", HfSyncConfig(repo_id=None))
    assert puller.pull_latest() is None
