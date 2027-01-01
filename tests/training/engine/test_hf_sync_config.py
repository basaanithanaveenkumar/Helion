"""Unit tests for ``HfSyncConfig``."""

import pytest
from pydantic import ValidationError

from helion.training.engine.hf_sync_config import HfSyncConfig


def test_defaults_enabled_with_helion_repo_and_selective_patterns() -> None:
    cfg = HfSyncConfig()
    assert cfg.enabled is True
    assert cfg.repo_id == "basaanithanaveenkumar/helion"
    assert cfg.interval_hours == 2.0
    assert cfg.push_on_best is True
    assert cfg.push_on_save is True
    assert cfg.private is False
    assert cfg.path_in_repo is None
    assert cfg.allow_patterns == [
        "latest.pt",
        "best_*.pt",
        "dataloader_state.json",
        "*.yaml",
        "tb/**",
    ]


def test_rejects_non_positive_interval_and_extra_keys() -> None:
    with pytest.raises(ValidationError):
        HfSyncConfig(interval_hours=0.0)
    with pytest.raises(ValidationError):
        HfSyncConfig(unknown_field="bad")  # type: ignore[call-arg]
