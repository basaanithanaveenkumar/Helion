"""Strict Pydantic configuration for RL Excursions (arXiv:2606.04272)."""

from typing import Any

from pydantic import ConfigDict, Field, field_validator, model_validator

from helion.core.strict_model import StrictModel


class RlExcursionConfig(StrictModel):
    """Validated settings for parallel same-snapshot RL + NTP gradient averaging."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rl_weight: float = Field(default=0.5, ge=0.0)
    ntp_weight: float = Field(default=0.5, ge=0.0)
    normalize_weights: bool = True
    grad_clip_norm: float = Field(default=1.0, ge=0.0)
    excursion_every_n_steps: int = Field(default=1, ge=1)

    @field_validator(
        "rl_weight", "ntp_weight", "grad_clip_norm", "excursion_every_n_steps", mode="before"
    )
    @classmethod
    def _reject_bool(cls, value: Any) -> Any:
        """Reject Python booleans passed into numeric configuration fields."""
        if isinstance(value, bool):
            raise ValueError("Boolean values are not allowed for numeric fields.")
        return value

    @model_validator(mode="after")
    def _validate_positive_weight_sum(self) -> "RlExcursionConfig":
        """Ensure at least one of ``rl_weight`` or ``ntp_weight`` is strictly positive."""
        if self.rl_weight + self.ntp_weight <= 0.0:
            raise ValueError("rl_weight + ntp_weight must be strictly positive.")
        return self
