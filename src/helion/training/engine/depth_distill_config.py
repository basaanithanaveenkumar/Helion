"""Strict Pydantic configuration for Helion depth distillation runs."""

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import ConfigDict, Field, StrictInt, ValidationError, model_validator

from helion.core.builder import _StrictSafeLoader
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.strict_model import StrictModel
from helion.training.engine.torch_titan_fp8_config import TorchTitanFp8Config


class DepthDistillConfig(StrictModel):
    """Validated hyperparameters and paths for depth distillation training."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    student_loops: int = Field(default=1, ge=1)
    teacher_loops: int = Field(default=4, ge=1)
    temperature: float = Field(default=1.0, gt=0.0)
    distill_weight: float = Field(default=1.0, ge=0.0)
    ce_weight: float = Field(default=0.0, ge=0.0)
    lr: float = Field(default=1e-4, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    grad_clip_norm: float = Field(default=1.0, ge=0.0)
    max_steps: int = Field(default=1000, ge=1)
    batch_size: int = Field(default=1, ge=1)
    grad_accum_steps: int = Field(default=1, ge=1)
    precision: Literal["bf16", "fp16", "fp32"] = "bf16"
    pure_bf16: bool = False
    flash_attention: Literal["auto", "fa4", "fa2", "sdpa", "off"] | None = None
    optimizer: dict[str, Any] | None = None
    schedule: dict[str, Any] | None = None
    warmup_fraction: float = Field(default=0.05, ge=0.0, lt=1.0)
    min_lr_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    use_gradient_checkpointing: bool = False
    checkpoint_every_n_layers: int = Field(default=1, ge=1)
    use_compile: bool = False
    truncated_bptt_steps: StrictInt | None = Field(default=None, ge=1)
    route_replay: bool | None = None
    torch_titan_fp8: TorchTitanFp8Config = Field(default_factory=TorchTitanFp8Config)
    save_every_steps: int = Field(default=500, ge=1)
    auto_resume: bool = False
    resume_from: str | None = None
    seed: int = 42
    output_dir: str = "outputs/runs/depth_distill"
    model_config_path: str | None = Field(default=None, alias="model_config")
    init_from: str | None = None
    train_cache_dir: str = "data/cache/tokens/pretrain_train_4k"
    val_cache_dir: str | None = "data/cache/tokens/pretrain_val_4k"
    seq_len: int = Field(default=4096, ge=1)
    log_every_steps: int = Field(default=50, ge=1)
    moe_aux_coeff: float = Field(default=0.01, ge=0.0)
    router_bias_rate: float = Field(default=0.001, ge=0.0)
    on_policy_generate: bool = False
    max_new_tokens: int = Field(default=32, ge=1)

    @model_validator(mode="after")
    def _validate_loop_counts(self) -> "DepthDistillConfig":
        """Validate loop bounds, resume exclusivity, and pure_bf16 precision pairing."""
        if self.teacher_loops < self.student_loops:
            raise ValueError(
                f"teacher_loops ({self.teacher_loops}) must be >= "
                f"student_loops ({self.student_loops})."
            )
        if self.init_from is not None and self.resume_from is not None:
            raise ValueError("init_from and resume_from are mutually exclusive; set only one.")
        if self.pure_bf16 and self.precision != "bf16":
            raise ValueError(
                f"pure_bf16=True requires precision='bf16', got {self.precision!r}."
            )
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DepthDistillConfig":
        """Load and validate a ``DepthDistillConfig`` from a YAML file."""
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Depth distillation config not found: {yaml_path}")
        try:
            data = yaml.load(yaml_path.read_text(encoding="utf-8"), Loader=_StrictSafeLoader)
        except yaml.YAMLError as exc:
            raise ConfigSchemaError(f"Invalid YAML in {yaml_path}: {exc}") from exc
        if not isinstance(data, dict):
            msg = f"Depth distillation config {yaml_path} must be a YAML mapping."
            raise ConfigSchemaError(msg)
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            raise ConfigSchemaError(f"Invalid DepthDistillConfig in {yaml_path}: {exc}") from exc
