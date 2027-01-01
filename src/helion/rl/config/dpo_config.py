"""Strict Pydantic configuration for Helion DPO preference alignment runs."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import ConfigDict, Field, ValidationError

from helion.core.builder import _StrictSafeLoader
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.strict_model import StrictModel

DpoLossType = Literal["sigmoid", "length_normalized", "ipo"]


class DpoConfig(StrictModel):
    """Validated hyperparameters, paths, and logging cadence for DPO post-training."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    model_config_path: str | None = Field(default=None, alias="model_config")
    init_from: str | None = None
    ref_model_path: str | None = None
    tokenizer_path: str | None = None
    data_mix: str = "configs/data/mixes/rl_preference_commercial_clean.yaml"
    metrics_config: str = "configs/metrics/dpo.yaml"
    output_dir: str = "outputs/runs/dpo/helion_dpo"
    beta: float = Field(default=0.1, gt=0.0)
    loss_type: DpoLossType = "sigmoid"
    label_smoothing: float = Field(default=0.0, ge=0.0, lt=0.5)
    sft_loss_weight: float = Field(default=0.0, ge=0.0)
    reference_free: bool = False
    max_seq_len: int = Field(default=2048, ge=16)
    batch_size: int = Field(default=2, ge=1)
    grad_accum_steps: int = Field(default=4, ge=1)
    lr: float = Field(default=5e-7, gt=0.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    grad_clip_norm: float = Field(default=1.0, ge=0.0)
    max_steps: int = Field(default=1000, ge=1)
    log_every_steps: int = Field(default=10, ge=1)
    save_every_steps: int = Field(default=250, ge=1)
    allow_teacher_tos: bool = False
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DpoConfig":
        """Load and validate a ``DpoConfig`` from a strict YAML file."""
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"DPO config not found: {yaml_path}")
        try:
            raw = yaml.load(yaml_path.read_text(encoding="utf-8"), Loader=_StrictSafeLoader)
        except yaml.YAMLError as exc:
            raise ConfigSchemaError(f"Invalid YAML in {yaml_path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigSchemaError(f"DPO config {yaml_path} must be a YAML mapping.")
        try:
            return cls.model_validate(raw)
        except ValidationError as exc:
            raise ConfigSchemaError(f"Invalid DpoConfig in {yaml_path}: {exc}") from exc
