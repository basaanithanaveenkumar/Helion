"""Strict Pydantic configuration for Helion pretraining runs."""

import math
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import ConfigDict, Field, StrictInt, ValidationError, model_validator

from helion.core.builder import _StrictSafeLoader
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.strict_model import StrictModel
from helion.training.engine.deepseek_mtp_config import DeepSeekMtpConfig
from helion.training.engine.hf_sync_config import HfSyncConfig
from helion.training.engine.loop_depth_loss_weight_config import LoopDepthLossWeightConfig
from helion.training.engine.mile_loss_config import MiLeLossConfig
from helion.training.engine.progressive_layer_config import ProgressiveLayerConfig
from helion.training.engine.torch_titan_fp8_config import TorchTitanFp8Config


def _default_best_metrics() -> dict[str, Literal["min", "max"]]:
    return {"val/loss": "min", "val/perplexity": "min", "val/bits_per_byte": "min"}


class TrainConfig(StrictModel):
    """Validated training hyperparameters, precision, checkpointing, and paths."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    precision: Literal["bf16", "fp16", "fp32"] = "bf16"
    pure_bf16: bool = False  # Cast weights/grads/states to bf16 (fits 1B on 12 GB GPUs).
    use_fp8: bool = False  # Enable optional Transformer Engine FP8 autocast (SM89+ only).
    fp8_recipe: Literal["delayed_scaling", "block_scaling", "current_scaling"] = "delayed_scaling"
    # Attention kernel override: auto (FA4->FA2->SDPA), fa4, fa2, sdpa, off, or null (per-layer).
    flash_attention: Literal["auto", "fa4", "fa2", "sdpa", "off"] | None = None
    optimizer: dict[str, Any] | None = None
    schedule: dict[str, Any] | None = None
    max_steps: int | None = Field(default=1000, ge=1)
    num_epochs: float | None = Field(default=None, gt=0.0)
    batch_size: int = Field(default=4, ge=1)
    grad_accum_steps: int = Field(default=1, ge=1)
    lr: float = Field(default=1e-3, gt=0.0)
    min_lr_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    warmup_fraction: float = Field(default=0.1, ge=0.0, lt=1.0)
    weight_decay: float = Field(default=0.1, ge=0.0)
    grad_clip_norm: float = Field(default=1.0, ge=0.0)
    router_bias_rate: float = Field(default=0.001, ge=0.0)
    moe_aux_coeff: float = Field(default=0.001, ge=0.0)
    z_loss_coeff: float = Field(default=0.0, ge=0.0)
    fused_linear_ce: bool = False  # Use cut-cross-entropy / tiled linear CE + fused z-loss.
    ponder_loss_coeff: float = Field(default=0.0, ge=0.0)
    ponder_prior_p: float = Field(default=0.2, gt=0.0, lt=1.0)
    eval_every_steps: int = Field(default=10000, ge=1)
    save_every_steps: int = Field(default=500, ge=1)
    save_only_best: bool = False
    best_metrics: dict[str, Literal["min", "max"]] = Field(
        default_factory=_default_best_metrics
    )
    seed: int = 42
    output_dir: str = "outputs/runs/pretrain"
    timestamp_output_dir: bool = False
    model_config_path: str | None = Field(default=None, alias="model_config")
    train_cache_dir: str = "data/cache/tokens/train"
    val_cache_dir: str | None = None
    tokenizer_path: str = "artifacts/tokenizer/super_bpe_64k/tokenizer.json"
    dataset_mode: Literal["full_pretrain", "mini_pretrain", "smoke_pretrain"] | None = None
    data_mix_config: str = "configs/data/mixes/wsd_pretrain.yaml"
    auto_prepare_data: bool = True
    use_rolling_cache: bool = False
    rolling_budget_gb: float = Field(default=50.0, gt=0.0)
    rolling_shard_tokens: int = Field(default=4_000_000, ge=1024)
    num_workers: int = Field(default=4, ge=0)
    rolling_prefetch_batches: int = Field(default=32, ge=0)
    rolling_poll_seconds: float = Field(default=0.01, gt=0.0)
    seq_len: int = Field(default=8192, ge=1)
    metrics_config: str = "configs/metrics/pretrain.yaml"
    use_compile: bool = False
    use_gradient_checkpointing: bool = False
    checkpoint_every_n_layers: int = Field(default=1, ge=1)
    use_mixed_depth_loops: bool = False  # Enable ELR mixed-depth pretraining schedule.
    fixed_num_loops: int | None = Field(default=None, ge=1)  # Pin exact k on every step.
    mixed_depth_mode: Literal[
        "warmup_then_sample", "alternating", "uniform", "phase_marker"
    ] = "uniform"
    mixed_depth_warmup_fraction: float = Field(default=0.5, ge=0.0, le=1.0)
    mixed_depth_warmup_steps: int | None = Field(default=None, ge=0)
    mixed_depth_stage_steps: int = Field(default=0, ge=0)
    mixed_depth_k1_prob: float | None = Field(default=None, gt=0.0, lt=1.0)
    # Sec 3.2 rotating within-step fraction of microbatches forced to k=1 (0.0 disables).
    mixed_depth_k1_override_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    # Explicit loop counts to sample uniformly (e.g., [1, 2, 4, 8]); None uses 1..max_loops.
    mixed_depth_loop_choices: list[StrictInt] | None = None
    # Explicit loop counts guaranteed in every optimizer step (e.g., [1] or [1, 2]).
    ensure_these_k_everystep: list[StrictInt] | None = None
    mixed_depth_phase_steps: int = Field(default=1000, ge=1)
    depth_lr_scaling: Literal["none", "inv_sqrt_k", "inv_k"] = "none"
    phase_rewarmup_steps: int = Field(default=0, ge=0)
    phase_rewarmup_start_scale: float = Field(default=0.1, gt=0.0, le=1.0)
    cooldown_steps: int = Field(default=0, ge=0)
    save_pre_decay_checkpoint: bool = True
    truncated_bptt_steps: StrictInt | None = Field(default=None, ge=1)
    # Optional runtime override for ElrLoopRunner cross-loop MoE route replay (None = model YAML).
    route_replay: bool | None = None
    progressive_layer_training: ProgressiveLayerConfig = Field(
        default_factory=ProgressiveLayerConfig
    )
    loop_depth_loss_weight: LoopDepthLossWeightConfig = Field(
        default_factory=LoopDepthLossWeightConfig
    )
    mile_loss: MiLeLossConfig = Field(default_factory=MiLeLossConfig)
    mtp: DeepSeekMtpConfig | None = None
    mtp_loss_coeff: float = Field(default=0.3, ge=0.0)
    histogram_every_steps: int = Field(default=500, ge=0)
    hf_sync: HfSyncConfig = Field(default_factory=HfSyncConfig)
    torch_titan_fp8: TorchTitanFp8Config = Field(default_factory=TorchTitanFp8Config)
    strict_grad_flow: bool = True
    init_from: str | None = None
    new_param_warmup_steps: int = Field(default=0, ge=0)
    auto_resume: bool = False
    auto_resume_from_hf: bool = False
    resume_from: str | None = None
    task_evals: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _require_stop_criterion(self) -> "TrainConfig":
        """Require a stop criterion and reject simultaneous ``init_from`` and ``resume_from``."""
        if not math.isfinite(self.mtp_loss_coeff):
            raise ValueError(f"mtp_loss_coeff must be finite, got {self.mtp_loss_coeff!r}.")
        if self.max_steps is None and self.num_epochs is None:
            raise ValueError("At least one of max_steps or num_epochs must be set.")
        if self.init_from is not None and self.resume_from is not None:
            raise ValueError("init_from and resume_from are mutually exclusive; set only one.")
        if self.mixed_depth_loop_choices is not None:
            if not self.mixed_depth_loop_choices:
                raise ValueError("mixed_depth_loop_choices must not be empty when set.")
            if any(c < 1 for c in self.mixed_depth_loop_choices):
                raise ValueError(
                    f"mixed_depth_loop_choices must contain integers >= 1, "
                    f"got {self.mixed_depth_loop_choices}."
                )
            if len(set(self.mixed_depth_loop_choices)) != len(self.mixed_depth_loop_choices):
                raise ValueError(
                    f"mixed_depth_loop_choices must not contain duplicates, "
                    f"got {self.mixed_depth_loop_choices}."
                )
        if self.ensure_these_k_everystep is not None:
            if not self.ensure_these_k_everystep:
                raise ValueError("ensure_these_k_everystep must not be empty when set.")
            if any(c < 1 for c in self.ensure_these_k_everystep):
                raise ValueError(
                    f"ensure_these_k_everystep must contain integers >= 1, "
                    f"got {self.ensure_these_k_everystep}."
                )
            if len(set(self.ensure_these_k_everystep)) != len(self.ensure_these_k_everystep):
                raise ValueError(
                    f"ensure_these_k_everystep must not contain duplicates, "
                    f"got {self.ensure_these_k_everystep}."
                )
            if self.fixed_num_loops is not None:
                raise ValueError(
                    "ensure_these_k_everystep cannot be combined with fixed_num_loops."
                )
        is_pure_k1 = (
            self.mixed_depth_mode == "warmup_then_sample"
            and self.mixed_depth_warmup_fraction >= 1.0
        )
        if (
            self.use_mixed_depth_loops
            and self.fixed_num_loops is None
            and not is_pure_k1
            and self.grad_accum_steps <= 1
            and self.mixed_depth_k1_override_fraction < 1.0
            and self.mixed_depth_loop_choices is not None
            and 1 not in self.mixed_depth_loop_choices
        ):
            raise ValueError(
                f"grad_accum_steps={self.grad_accum_steps} with "
                f"mixed_depth_loop_choices={self.mixed_depth_loop_choices} (excluding 1) and "
                f"mixed_depth_k1_override_fraction={self.mixed_depth_k1_override_fraction} would "
                f"never run k=1 (0% of steps). Set grad_accum_steps >= 2 or include 1 in "
                f"mixed_depth_loop_choices."
            )
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        """Load and validate a ``TrainConfig`` from a YAML file."""
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Training config not found: {yaml_path}")
        try:
            data = yaml.load(yaml_path.read_text(encoding="utf-8"), Loader=_StrictSafeLoader)
        except yaml.YAMLError as exc:
            raise ConfigSchemaError(f"Invalid YAML in {yaml_path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigSchemaError(f"Training config {yaml_path} must be a YAML mapping.")
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            raise ConfigSchemaError(f"Invalid TrainConfig in {yaml_path}: {exc}") from exc
