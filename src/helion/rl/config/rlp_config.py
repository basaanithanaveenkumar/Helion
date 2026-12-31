"""Strict Pydantic configuration for RLP information-gain reinforcement pretraining."""

from typing import Any, Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from helion.core.strict_model import StrictModel

_NUMERIC_FIELDS = (
    "group_size",
    "num_positions",
    "entropy_top_frac",
    "max_thought_tokens",
    "min_thought_tokens",
    "min_budget_tokens",
    "lookahead_k",
    "ema_tau",
    "clip_eps_low",
    "clip_eps_high",
    "kl_coeff",
    "lambda_ntp",
    "truncation_penalty",
    "temperature",
    "grad_clip_norm",
    "seed",
    "think_start_id",
    "think_end_id",
)


class RlpConfig(StrictModel):
    """Validated settings for RLP with lagged EMA teacher and optional NTP anchor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    group_size: int = Field(default=8, ge=2)
    num_positions: int = Field(default=16, ge=1)
    position_sampler: Literal["uniform", "entropy_top_k"] = "entropy_top_k"
    entropy_top_frac: float = Field(default=0.2, gt=0.0, le=1.0)
    max_thought_tokens: int = Field(default=128, ge=1)
    min_thought_tokens: int = Field(default=1, ge=0)
    dynamic_budget: bool = False
    min_budget_tokens: int = Field(default=32, ge=1)
    lookahead_k: int = Field(default=1, ge=1)
    teacher_mode: Literal["ema", "frozen", "live"] = "ema"
    ema_tau: float = Field(default=0.999, ge=0.0, le=1.0)
    advantage_mode: Literal["unbiased", "grpo_zscore"] = "unbiased"
    clip_eps_low: float = Field(default=0.2, gt=0.0, lt=1.0)
    clip_eps_high: float = Field(default=0.28, gt=0.0, lt=1.0)
    kl_coeff: float = Field(default=0.0, ge=0.0)
    lambda_ntp: float = Field(default=0.0, ge=0.0)
    truncation_penalty: float = Field(default=0.0, ge=0.0)
    temperature: float = Field(default=0.8, gt=0.0)
    grad_clip_norm: float = Field(default=1.0, ge=0.0)
    seed: int = 42
    think_start_id: int | None = None
    think_end_id: int | None = None

    @field_validator(*_NUMERIC_FIELDS, mode="before")
    @classmethod
    def _reject_bool_numeric(cls, value: Any) -> Any:
        """Reject boolean values passed to integer or float config fields."""
        if isinstance(value, bool):
            raise ValueError(f"Boolean value {value!r} is not allowed for a numeric field.")
        return value

    @model_validator(mode="after")
    def _validate_bounds(self) -> "RlpConfig":
        """Validate cross-field token bounds and optional special-token IDs."""
        if self.min_thought_tokens > self.max_thought_tokens:
            raise ValueError(
                f"min_thought_tokens ({self.min_thought_tokens}) must be <= "
                f"max_thought_tokens ({self.max_thought_tokens})."
            )
        if self.min_budget_tokens > self.max_thought_tokens:
            raise ValueError(
                f"min_budget_tokens ({self.min_budget_tokens}) must be <= "
                f"max_thought_tokens ({self.max_thought_tokens})."
            )
        if self.think_start_id is not None and self.think_start_id < 0:
            raise ValueError(f"think_start_id must be >= 0, got {self.think_start_id}.")
        if self.think_end_id is not None and self.think_end_id < 0:
            raise ValueError(f"think_end_id must be >= 0, got {self.think_end_id}.")
        return self
