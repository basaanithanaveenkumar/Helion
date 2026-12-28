"""Strict Pydantic configuration for Race Engineering GPU pod launches."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, ValidationError

from helion.core.builder import _StrictSafeLoader
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.strict_model import StrictModel


class RaceConfig(StrictModel):
    """Validated Race Engineering CLI pod, SSH/SCP, and remote training settings."""

    type: Literal["race"] = "race"
    gpu_slice_id: int = Field(ge=1)
    template_id: int = Field(ge=1)
    pod_name: str = Field(default="helion-pretrain-pod", min_length=1)
    disk_gb: int = Field(default=50, ge=10)
    storage_ids: list[int] = Field(default_factory=list)
    ssh_user: str = Field(default="root", min_length=1)
    ssh_host: str | None = None
    ssh_port: int | None = Field(default=None, ge=1, le=65535)
    remote_repo_dir: str = "/workspace/Helion"
    remote_output_dir: str = "outputs/runs"
    local_output_dir: str = "outputs/runs"
    train_config: str = "configs/training/pretrain/helion_8b_elr_looped.yaml"
    pause_on_stop: bool = True
    base_url: str | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RaceConfig":
        """Load and validate a ``RaceConfig`` from a YAML file."""
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Race config file not found: {yaml_path}")
        try:
            raw = yaml.load(yaml_path.read_text(encoding="utf-8"), Loader=_StrictSafeLoader)
        except yaml.YAMLError as exc:
            raise ConfigSchemaError(f"Invalid YAML in {yaml_path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigSchemaError(f"Race config in {yaml_path} must be a YAML mapping.")
        try:
            return cls.model_validate(raw)
        except ValidationError as exc:
            raise ConfigSchemaError(f"Invalid RaceConfig in {yaml_path}: {exc}") from exc
