"""Strict Pydantic configuration for Helion loguru experiment logging."""

from pathlib import Path

import yaml
from pydantic import Field, ValidationError

from helion.core.builder import _StrictSafeLoader
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.strict_model import StrictModel


class LoggingConfig(StrictModel):
    """Validated log level, interval, rotation, and retention settings for loguru."""

    level: str = "INFO"
    log_every_n_steps: int = Field(default=10, ge=1)
    rotation: str | None = "50 MB"
    retention: str | int | None = 10
    filename: str = "train.log"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "LoggingConfig":
        """Load and validate a ``LoggingConfig`` from a YAML file."""
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Logging config not found: {yaml_path}")
        try:
            raw = yaml.load(yaml_path.read_text(encoding="utf-8"), Loader=_StrictSafeLoader)
        except yaml.YAMLError as exc:
            raise ConfigSchemaError(f"Invalid YAML in {yaml_path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigSchemaError(f"Logging config {yaml_path} must be a YAML mapping.")
        try:
            return cls.model_validate(raw)
        except ValidationError as exc:
            raise ConfigSchemaError(f"Invalid LoggingConfig in {yaml_path}: {exc}") from exc
