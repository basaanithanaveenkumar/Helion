"""Unit tests for ``HfSyncConfig``."""

import pytest
from pydantic import ValidationError

from helion.training.engine.hf_sync_config import HfSyncConfig


def test_defaults_disabled_with_two_hour_interval() -> None:
    cfg = HfSyncConfig()
    assert cfg.enabled is False
    assert cfg.repo_id is None
    assert cfg.interval_hours == 2.0
    assert cfg.private is True
    assert cfg.path_in_repo is None


def test_rejects_non_positive_interval_and_extra_keys() -> None:
    with pytest.raises(ValidationError):
        HfSyncConfig(interval_hours=0.0)
    with pytest.raises(ValidationError):
        HfSyncConfig(unknown_field="bad")  # type: ignore[call-arg]
