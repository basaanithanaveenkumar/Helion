"""Strict Pydantic configuration for Dory2.0-style RLVR/GRPO post-training."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import ConfigDict, Field, ValidationError, model_validator

from helion.core.builder import _StrictSafeLoader
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.strict_model import StrictModel


class GrpoConfig(StrictModel):
    """Validated settings for GRPO with Dory2.0 loop-split and difficulty curriculum."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    group_size: int = Field(default=8, ge=2)
    clip_eps: float = Field(default=0.2, gt=0.0, lt=1.0)
    kl_coeff: float = Field(default=0.01, ge=0.0)
    adv_eps: float = Field(default=1e-6, gt=0.0)
    # Dory2.0 default loop allocation across k=(4, 3, 2, 1): 4:1:1:1.
    loop_split_weights: dict[int, int] = Field(
        default_factory=lambda: {4: 4, 3: 1, 2: 1, 1: 1}
    )
    curriculum_enabled: bool = True
    difficulty_min: float = Field(default=0.1, ge=0.0, le=1.0)
    difficulty_max: float = Field(default=0.9, ge=0.0, le=1.0)
    difficulty_ema_alpha: float = Field(default=0.2, gt=0.0, le=1.0)
    grad_clip_norm: float = Field(default=1.0, ge=0.0)
    seed: int = 42
    # Optional pipeline fields (defaults preserve full backward compatibility).
    model_config_path: str | None = Field(default=None, alias="model_config")
    init_from: str | None = None
    ref_model_path: str | None = None
    tokenizer_path: str | None = None
    data_mix: str = "configs/data/mixes/rlvr_commercial_clean.yaml"
    metrics_config: str = "configs/metrics/grpo.yaml"
    output_dir: str = "outputs/runs/grpo/helion_grpo"
    max_new_tokens: int = Field(default=64, ge=1)
    temperature: float = Field(default=1.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    lr: float = Field(default=1e-6, gt=0.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    max_steps: int = Field(default=500, ge=1)
    log_every_steps: int = Field(default=10, ge=1)
    save_every_steps: int = Field(default=100, ge=1)
    allow_teacher_tos: bool = False
    precision: Literal["fp32", "bf16"] = "fp32"
    use_8bit_optimizer: bool = False
    use_gradient_checkpointing: bool = False
    checkpoint_every_n_layers: int = Field(default=1, ge=1)
    chat_template: str = "helion_chatml"
    enable_thinking: bool | None = None

    @model_validator(mode="after")
    def _validate_ranges(self) -> "GrpoConfig":
        if not self.loop_split_weights or any(
            k < 1 or w <= 0 for k, w in self.loop_split_weights.items()
        ):
            raise ValueError(
                "loop_split_weights must map positive loop counts to positive weights."
            )
        if self.difficulty_min >= self.difficulty_max:
            raise ValueError(
                f"difficulty_min ({self.difficulty_min}) must be < "
                f"difficulty_max ({self.difficulty_max})."
            )
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GrpoConfig":
        """Load and validate a ``GrpoConfig`` from a strict YAML file."""
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"GRPO config not found: {yaml_path}")
        try:
            raw = yaml.load(yaml_path.read_text(encoding="utf-8"), Loader=_StrictSafeLoader)
        except yaml.YAMLError as exc:
            raise ConfigSchemaError(f"Invalid YAML in {yaml_path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigSchemaError(f"GRPO config {yaml_path} must be a YAML mapping.")
        try:
            return cls.model_validate(raw)
        except ValidationError as exc:
            raise ConfigSchemaError(f"Invalid GrpoConfig in {yaml_path}: {exc}") from exc
