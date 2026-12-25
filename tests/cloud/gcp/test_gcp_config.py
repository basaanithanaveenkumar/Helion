"""Unit tests for ``GcpConfig`` schema validation and YAML loading (Spec §5 M5)."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from helion.cloud.gcp.gcp_config import GcpConfig
from helion.core.errors.config_schema_error import ConfigSchemaError

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GCP_YAML = REPO_ROOT / "configs" / "cloud" / "gcp.yaml"


def test_from_yaml_loads_repo_gcp_config() -> None:
    """Verify ``configs/cloud/gcp.yaml`` loads with expected M5 defaults and GCS URI."""
    config = GcpConfig.from_yaml(DEFAULT_GCP_YAML)

    assert config.type == "gcp"
    assert config.project_id == "your-gcp-project-id"
    assert config.zone == "us-central1-a"
    assert config.instance_name == "helion-pretrain-vm"
    assert config.machine_type == "g2-standard-12"
    assert config.accelerator_type == "nvidia-l4"
    assert config.accelerator_count == 1
    assert config.spot is True
    assert config.image_family == "pytorch-2-7-cu128-ubuntu-2204-nvidia-570"
    assert config.image_project == "deeplearning-platform-release"
    assert config.boot_disk_size_gb == 200
    assert config.gcs_bucket == "your-helion-runs-bucket"
    assert config.remote_repo_dir == "/opt/helion"
    assert config.remote_output_dir == "outputs/runs"
    assert config.local_output_dir == "outputs/runs"
    assert config.train_config == "configs/training/pretrain/config.yaml"
    assert config.gpu_poll_seconds == 2.0
    assert config.delete_on_stop is True
    assert config.max_run_hours is None
    assert config.gcs_run_uri() == "gs://your-helion-runs-bucket/helion-pretrain-vm/outputs/runs"


def test_minimal_config_defaults_and_gcs_run_uri() -> None:
    """Verify ``GcpConfig`` populates defaults and builds ``gcs_run_uri()`` (Spec §5 M5)."""
    config = GcpConfig(project_id="helion-prod", gcs_bucket="helion-artifacts")

    assert config.type == "gcp"
    assert config.zone == "us-central1-a"
    assert config.instance_name == "helion-pretrain-vm"
    assert config.spot is True
    assert config.delete_on_stop is True
    assert config.gcs_run_uri() == "gs://helion-artifacts/helion-pretrain-vm/outputs/runs"


def test_strict_model_rejects_unknown_fields(tmp_path: Path) -> None:
    """Verify unknown fields fail direct ``StrictModel`` init and ``from_yaml`` (Spec §5 M5)."""
    with pytest.raises(ValidationError):
        GcpConfig(
            project_id="helion-prod",
            gcs_bucket="helion-artifacts",
            unexpected_key="forbidden",  # type: ignore[call-arg]
        )

    bad_yaml = tmp_path / "unknown_field.yaml"
    bad_yaml.write_text(
        "project_id: helion-prod\ngcs_bucket: helion-artifacts\nunknown_flag: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigSchemaError):
        GcpConfig.from_yaml(bad_yaml)


def test_from_yaml_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    """Verify ``GcpConfig.from_yaml`` raises ``FileNotFoundError`` for missing paths."""
    missing_path = tmp_path / "missing_gcp.yaml"
    with pytest.raises(FileNotFoundError):
        GcpConfig.from_yaml(missing_path)


@pytest.mark.parametrize(
    "raw_yaml",
    [
        "project_id: [unterminated\n",
        "project_id: proj-a\ngcs_bucket: bucket-a\nzone: us-central1-a\nzone: us-west1-a\n",
        "- item_one\n- item_two\n",
    ],
    ids=["malformed_yaml", "duplicate_keys", "non_mapping_root"],
)
def test_from_yaml_invalid_syntax_or_duplicate_keys_raises_schema_error(
    tmp_path: Path,
    raw_yaml: str,
) -> None:
    """Verify malformed YAML, duplicate keys, and non-dict roots raise ``ConfigSchemaError``."""
    config_file = tmp_path / "invalid.yaml"
    config_file.write_text(raw_yaml, encoding="utf-8")

    with pytest.raises(ConfigSchemaError):
        GcpConfig.from_yaml(config_file)


@pytest.mark.parametrize(
    ("field_line", "invalid_kwargs"),
    [
        ("accelerator_count: 0", {"accelerator_count": 0}),
        ("boot_disk_size_gb: 10", {"boot_disk_size_gb": 10}),
        ("gpu_poll_seconds: 0.0", {"gpu_poll_seconds": 0.0}),
        ("gpu_poll_seconds: -1.5", {"gpu_poll_seconds": -1.5}),
        ("max_run_hours: 0.0", {"max_run_hours": 0.0}),
        ("max_run_hours: -2.0", {"max_run_hours": -2.0}),
    ],
    ids=["zero_accel", "small_disk", "zero_poll", "neg_poll", "zero_hours", "neg_hours"],
)
def test_invalid_numeric_bounds_rejected(
    tmp_path: Path, field_line: str, invalid_kwargs: dict[str, int | float]
) -> None:
    """Verify out-of-range numeric settings raise ``ValidationError`` / ``ConfigSchemaError``."""
    with pytest.raises(ValidationError):
        GcpConfig(
            project_id="helion-prod",
            gcs_bucket="helion-artifacts",
            **invalid_kwargs,  # type: ignore[arg-type]
        )

    bad_yaml = tmp_path / "bad_bounds.yaml"
    bad_yaml.write_text(
        f"project_id: helion-prod\ngcs_bucket: helion-artifacts\n{field_line}\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigSchemaError):
        GcpConfig.from_yaml(bad_yaml)
