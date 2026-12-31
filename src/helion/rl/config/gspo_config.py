"""Strict Pydantic configuration for Group Sequence Policy Optimization (GSPO)."""

from typing import Literal

from pydantic import ConfigDict, Field, field_validator

from helion.core.strict_model import StrictModel

_NUMERIC_FIELDS = (
    "group_size",
    "clip_eps_low",
    "clip_eps_high",
    "kl_coeff",
    "adv_eps",
    "grad_clip_norm",
    "seed",
)


class GspoConfig(StrictModel):
    """Validated settings for GSPO (Zheng et al., 2025, arXiv:2507.18071)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    group_size: int = Field(default=8, ge=2)
    clip_eps_low: float = Field(default=3e-4, gt=0.0, lt=1.0)
    clip_eps_high: float = Field(default=4e-4, gt=0.0, lt=1.0)
    kl_coeff: float = Field(default=0.0, ge=0.0)
    adv_eps: float = Field(default=1e-6, gt=0.0)
    variant: Literal["sequence", "token_sg"] = "sequence"
    grad_clip_norm: float = Field(default=1.0, ge=0.0)
    seed: int = 42

    @field_validator(*_NUMERIC_FIELDS, mode="before")
    @classmethod
    def _reject_bool(cls, value: object) -> object:
        """Reject Python booleans for numeric configuration fields."""
        if isinstance(value, bool):
            raise ValueError("Boolean values are not allowed for numeric GSPO fields.")
        return value
