"""Strict Pydantic configuration for Microsoft Research RPT next-token reasoning."""

from typing import Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from helion.core.strict_model import StrictModel

PromptTemplateName = Literal["v0", "v1", "v2", "v3", "v4", "v5", "v6"]
RewardModeName = Literal["prefix_match", "first_token", "dense", "conditional_dense"]


class RptConfig(StrictModel):
    """Validated Table 5 hyperparameters for Reinforcement Pre-Training (RPT)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    group_size: int = Field(default=8, ge=2)
    temperature: float = Field(default=0.8, gt=0.0)
    kl_coeff: float = Field(default=0.0, ge=0.0)
    entropy_coeff: float = Field(default=0.0, ge=0.0)
    clip_eps: float = Field(default=0.2, gt=0.0, lt=1.0)
    lr: float = Field(default=1e-6, gt=0.0)
    max_response_tokens: int = Field(default=4096, ge=1)
    dynamic_sampling_enabled: bool = True
    dynamic_sampling_start_step: int = Field(default=500, ge=0)
    prompt_template: PromptTemplateName = "v0"
    reward_mode: RewardModeName = "prefix_match"
    proxy_top_k: int = Field(default=16, ge=2)
    entropy_thresholds: tuple[float, float, float] = (0.5, 1.0, 1.5)
    min_entropy_threshold: float = Field(default=0.5, ge=0.0)
    grad_clip_norm: float = Field(default=1.0, ge=0.0)
    seed: int = 42

    @field_validator(
        "group_size",
        "temperature",
        "kl_coeff",
        "entropy_coeff",
        "clip_eps",
        "lr",
        "max_response_tokens",
        "dynamic_sampling_start_step",
        "proxy_top_k",
        "min_entropy_threshold",
        "grad_clip_norm",
        "seed",
        mode="before",
    )
    @classmethod
    def _reject_bool_numeric(cls, value: object) -> object:
        """Reject Python booleans for numeric configuration fields."""
        if isinstance(value, bool):
            raise ValueError("Boolean value is not allowed for numeric field.")
        return value

    @field_validator("entropy_thresholds", mode="before")
    @classmethod
    def _reject_bool_thresholds(cls, value: object) -> object:
        """Reject boolean elements inside entropy_thresholds."""
        if isinstance(value, (list, tuple)) and any(isinstance(v, bool) for v in value):
            raise ValueError("Boolean values are not allowed inside entropy_thresholds.")
        return value

    @model_validator(mode="after")
    def _validate_thresholds(self) -> "RptConfig":
        """Ensure entropy_thresholds are non-negative and strictly increasing."""
        low, mid, high = self.entropy_thresholds
        if low < 0.0 or not (low < mid < high):
            raise ValueError(
                f"entropy_thresholds must be non-negative and strictly increasing, "
                f"got {self.entropy_thresholds}."
            )
        return self
