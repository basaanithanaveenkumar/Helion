"""Strict Pydantic configuration for Google Colab CLI training launches."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, ValidationError

from helion.core.builder import _StrictSafeLoader
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.strict_model import StrictModel


class ColabConfig(StrictModel):
    """Validated config for ``googlecolab/google-colab-cli`` remote training runs."""

    type: Literal["colab"] = "colab"
    session_name: str = Field(default="helion-pretrain", min_length=1)
    gpu: str | None = "T4"
    tpu: str | None = None
    high_mem: bool = True
    auth_mode: Literal["oauth2", "adc"] = "oauth2"
    mount_drive: bool = True
    drive_mount_path: str = "/content/drive"
    save_to_drive: bool = True
    drive_output_dir: str = "/content/drive/MyDrive/helion/outputs"
    remote_repo_dir: str = "/content/Helion"
    remote_output_dir: str = "/content/Helion/outputs"
    local_output_dir: str = "outputs/runs"
    recipe_config: str = "configs/training/pretrain/config.yaml"
    download_on_complete: bool = True
    stop_on_complete: bool = True
    install_package: bool = True

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ColabConfig":
        """Load and validate a ``ColabConfig`` from a YAML file."""
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Colab config file not found: {yaml_path}")
        try:
            raw = yaml.load(yaml_path.read_text(encoding="utf-8"), Loader=_StrictSafeLoader)
        except yaml.YAMLError as exc:
            raise ConfigSchemaError(f"Invalid YAML in {yaml_path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigSchemaError(f"Colab config in {yaml_path} must be a YAML mapping.")
        try:
            return cls.model_validate(raw)
        except ValidationError as exc:
            raise ConfigSchemaError(f"Invalid ColabConfig in {yaml_path}: {exc}") from exc
