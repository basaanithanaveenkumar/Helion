"""Strict Pydantic configuration for Google Cloud GPU experiment launches."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, ValidationError

from helion.core.builder import _StrictSafeLoader
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.strict_model import StrictModel


class GcpConfig(StrictModel):
    """Validated GCP Compute Engine VM, GCS sync, and remote training configuration."""

    type: Literal["gcp"] = "gcp"
    project_id: str = Field(min_length=1)
    zone: str = Field(default="us-central1-a", min_length=1)
    instance_name: str = Field(default="helion-pretrain-vm", min_length=1)
    machine_type: str = Field(default="g2-standard-12", min_length=1)
    accelerator_type: str = Field(default="nvidia-l4", min_length=1)
    accelerator_count: int = Field(default=1, ge=1)
    spot: bool = True
    image_family: str = "pytorch-2-7-cu128-ubuntu-2204-nvidia-570"
    image_project: str = "deeplearning-platform-release"
    boot_disk_size_gb: int = Field(default=200, ge=20)
    gcs_bucket: str = Field(min_length=1)
    remote_repo_dir: str = "/opt/helion"
    remote_output_dir: str = "outputs/runs"
    local_output_dir: str = "outputs/runs"
    train_config: str = "configs/training/smoke.yaml"
    gpu_poll_seconds: float = Field(default=2.0, gt=0.0)
    delete_on_stop: bool = True
    max_run_hours: float | None = Field(default=None, gt=0.0)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GcpConfig":
        """Load and validate a ``GcpConfig`` from a YAML file."""
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"GCP config file not found: {yaml_path}")
        try:
            raw = yaml.load(yaml_path.read_text(encoding="utf-8"), Loader=_StrictSafeLoader)
        except yaml.YAMLError as exc:
            raise ConfigSchemaError(f"Invalid YAML in {yaml_path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigSchemaError(f"GCP config in {yaml_path} must be a YAML mapping.")
        try:
            return cls.model_validate(raw)
        except ValidationError as exc:
            raise ConfigSchemaError(f"Invalid GcpConfig in {yaml_path}: {exc}") from exc

    def gcs_run_uri(self) -> str:
        """Return ``gs://<gcs_bucket>/<instance_name>/outputs/runs``."""
        bucket = self.gcs_bucket.strip("/")
        instance = self.instance_name.strip("/")
        return f"gs://{bucket}/{instance}/outputs/runs"
