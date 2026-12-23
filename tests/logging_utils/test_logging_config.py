"""Unit tests for LoggingConfig schema and YAML loader."""

from pathlib import Path

import pytest

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.logging_utils.logging_config import LoggingConfig

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_load_default_logging_yaml() -> None:
    """configs/logging/default.yaml loads with expected loguru defaults."""
    cfg = LoggingConfig.from_yaml(REPO_ROOT / "configs" / "logging" / "default.yaml")
    assert cfg.level == "INFO"
    assert cfg.filename == "train.log"
    assert cfg.rotation == "50 MB"
    assert cfg.retention == 10
    assert cfg.log_every_n_steps == 10


def test_logging_config_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    """Non-existent YAML file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        LoggingConfig.from_yaml(tmp_path / "missing_logging.yaml")


def test_logging_config_rejects_unknown_keys_and_invalid_values(tmp_path: Path) -> None:
    """Unknown keys or out-of-range step intervals raise ConfigSchemaError."""
    unknown = tmp_path / "unknown.yaml"
    unknown.write_text("level: INFO\nextra_field: 1\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        LoggingConfig.from_yaml(unknown)

    bad_step = tmp_path / "bad_step.yaml"
    bad_step.write_text("log_every_n_steps: 0\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        LoggingConfig.from_yaml(bad_step)


def test_logging_config_rejects_invalid_and_non_mapping_yaml(tmp_path: Path) -> None:
    """Invalid YAML syntax or top-level sequence raises ConfigSchemaError."""
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("level: [broken\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        LoggingConfig.from_yaml(invalid)

    seq = tmp_path / "seq.yaml"
    seq.write_text("- INFO\n- DEBUG\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        LoggingConfig.from_yaml(seq)


def test_logging_config_rejects_duplicate_keys(tmp_path: Path) -> None:
    """Duplicate YAML keys raise ConfigSchemaError via _StrictSafeLoader."""
    dup = tmp_path / "dup.yaml"
    dup.write_text("level: INFO\nlevel: DEBUG\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        LoggingConfig.from_yaml(dup)
