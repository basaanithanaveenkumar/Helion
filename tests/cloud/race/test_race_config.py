"""Unit tests for RaceConfig validation and YAML loading."""

from pathlib import Path

import pytest

from helion.cloud.race.race_config import RaceConfig
from helion.core.errors.config_schema_error import ConfigSchemaError


def test_race_config_loads_shipped_yaml() -> None:
    """configs/cloud/race.yaml loads cleanly with expected defaults."""
    cfg = RaceConfig.from_yaml("configs/cloud/race.yaml")
    assert cfg.type == "race"
    assert cfg.gpu_slice_id == 17
    assert cfg.template_id == 1
    assert cfg.pause_on_stop is True
    assert cfg.train_config == "configs/training/pretrain/helion_8b_elr_looped.yaml"


def test_race_config_rejects_extra_keys_and_invalid_values(tmp_path: Path) -> None:
    """Unknown keys and out-of-range fields raise ConfigSchemaError."""
    bad = tmp_path / "bad.yaml"
    bad.write_text("gpu_slice_id: 0\ntemplate_id: 1\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        RaceConfig.from_yaml(bad)
    extra = tmp_path / "extra.yaml"
    extra.write_text("gpu_slice_id: 17\ntemplate_id: 1\nunknown_field: 1\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        RaceConfig.from_yaml(extra)
