"""Strict Pydantic configuration for pure-PyTorch PPO post-training runs."""

from pathlib import Path

import yaml
from pydantic import ConfigDict, Field, ValidationError

from helion.core.builder import _StrictSafeLoader
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.strict_model import StrictModel


class PpoConfig(StrictModel):
    """Validated hyperparameters and paths for online PPO (actor + critic + GAE)."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    model_config_path: str | None = Field(default=None, alias="model_config")
    init_from: str | None = None
    ref_model_path: str | None = None
    tokenizer_path: str | None = None
    data_mix: str = "configs/data/mixes/rlvr_commercial_clean.yaml"
    metrics_config: str = "configs/metrics/ppo.yaml"
    output_dir: str = "outputs/runs/ppo/helion_ppo"
    clip_eps: float = Field(default=0.2, gt=0.0, lt=1.0)
    vf_clip_eps: float = Field(default=0.2, gt=0.0)
    vf_coeff: float = Field(default=0.5, ge=0.0)
    entropy_coeff: float = Field(default=0.01, ge=0.0)
    kl_coeff: float = Field(default=0.02, ge=0.0)
    gamma: float = Field(default=1.0, gt=0.0, le=1.0)
    gae_lambda: float = Field(default=0.95, ge=0.0, le=1.0)
    ppo_epochs: int = Field(default=2, ge=1)
    max_new_tokens: int = Field(default=64, ge=1)
    temperature: float = Field(default=1.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    batch_size: int = Field(default=2, ge=1)
    lr: float = Field(default=1e-6, gt=0.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    grad_clip_norm: float = Field(default=1.0, ge=0.0)
    max_steps: int = Field(default=500, ge=1)
    log_every_steps: int = Field(default=10, ge=1)
    save_every_steps: int = Field(default=100, ge=1)
    allow_teacher_tos: bool = False
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PpoConfig":
        """Load and validate a ``PpoConfig`` from a strict YAML file."""
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"PPO config not found: {yaml_path}")
        try:
            raw = yaml.load(yaml_path.read_text(encoding="utf-8"), Loader=_StrictSafeLoader)
        except yaml.YAMLError as exc:
            raise ConfigSchemaError(f"Invalid YAML in {yaml_path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigSchemaError(f"PPO config {yaml_path} must be a YAML mapping.")
        try:
            return cls.model_validate(raw)
        except ValidationError as exc:
            raise ConfigSchemaError(f"Invalid PpoConfig in {yaml_path}: {exc}") from exc
