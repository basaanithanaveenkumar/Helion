"""Unit tests for ColabConfig schema and YAML loader."""

from pathlib import Path

import pytest

from helion.cloud.colab.colab_config import ColabConfig
from helion.core.errors.config_schema_error import ConfigSchemaError

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_load_default_colab_yaml() -> None:
    """configs/cloud/colab.yaml loads with expected Drive, GPU, and lifecycle defaults."""
    cfg = ColabConfig.from_yaml(REPO_ROOT / "configs" / "cloud" / "colab.yaml")
    assert cfg.type == "colab"
    assert cfg.mount_drive is True
    assert cfg.save_to_drive is True
    assert cfg.download_on_complete is True
    assert cfg.stop_on_complete is True
    assert cfg.gpu == "T4"
    assert cfg.high_mem is True


def test_colab_config_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    """Loading a non-existent YAML path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        ColabConfig.from_yaml(tmp_path / "missing_colab.yaml")


def test_colab_config_rejects_unknown_keys(tmp_path: Path) -> None:
    """StrictModel extra='forbid' rejects unexpected fields via ConfigSchemaError."""
    bad = tmp_path / "unknown.yaml"
    bad.write_text("type: colab\nunknown_flag: true\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        ColabConfig.from_yaml(bad)


def test_colab_config_rejects_malformed_and_non_mapping_yaml(tmp_path: Path) -> None:
    """Malformed YAML syntax or top-level non-mapping raises ConfigSchemaError."""
    malformed = tmp_path / "malformed.yaml"
    malformed.write_text("type: colab\ngpu: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        ColabConfig.from_yaml(malformed)

    non_map = tmp_path / "list.yaml"
    non_map.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        ColabConfig.from_yaml(non_map)


def test_colab_config_rejects_duplicate_yaml_keys(tmp_path: Path) -> None:
    """Duplicate keys in YAML are rejected by _StrictSafeLoader with ConfigSchemaError."""
    dup = tmp_path / "duplicate.yaml"
    dup.write_text("type: colab\ngpu: T4\ngpu: A100\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        ColabConfig.from_yaml(dup)
