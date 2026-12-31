"""Strict Pydantic configuration for DAPO post-training."""

from typing import Any

from pydantic import ConfigDict, Field, field_validator, model_validator

from helion.core.strict_model import StrictModel


class DapoConfig(StrictModel):
    """Validated settings for DAPO (Decoupled Clip and Dynamic Sampling Policy Optimization)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    group_size: int = Field(default=8, ge=2)
    clip_eps_low: float = Field(default=0.2, gt=0.0, lt=1.0)
    clip_eps_high: float = Field(default=0.28, gt=0.0)
    kl_coeff: float = Field(default=0.0, ge=0.0)
    adv_eps: float = Field(default=1e-6, gt=0.0)
    dynamic_sampling: bool = True
    overlong_max_len: int = Field(default=4096, ge=1)
    overlong_buffer_len: int = Field(default=512, ge=1)
    overlong_penalty_factor: float = Field(default=1.0, ge=0.0)
    token_level_loss: bool = True
    grad_clip_norm: float = Field(default=1.0, ge=0.0)
    seed: int = 42

    @field_validator(
        "group_size",
        "clip_eps_low",
        "clip_eps_high",
        "kl_coeff",
        "adv_eps",
        "overlong_max_len",
        "overlong_buffer_len",
        "overlong_penalty_factor",
        "grad_clip_norm",
        "seed",
        mode="before",
    )
    @classmethod
    def _reject_bool(cls, value: Any) -> Any:
        """Reject boolean values passed for numeric fields."""
        if isinstance(value, bool):
            raise ValueError(f"Boolean value {value!r} is not allowed for a numeric field.")
        return value

    @model_validator(mode="after")
    def _validate_ranges(self) -> "DapoConfig":
        """Validate cross-field constraints for overlong buffer length."""
        if self.overlong_buffer_len > self.overlong_max_len:
            raise ValueError(
                f"overlong_buffer_len ({self.overlong_buffer_len}) must be <= "
                f"overlong_max_len ({self.overlong_max_len})."
            )
        return self
