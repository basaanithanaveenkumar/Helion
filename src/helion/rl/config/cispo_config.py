"""Strict Pydantic configuration for MiniMax-M1 CISPO post-training."""

from typing import Any

from pydantic import ConfigDict, Field, field_validator

from helion.core.strict_model import StrictModel


def _reject_bool(value: Any) -> Any:
    """Reject boolean values where numeric configuration fields are expected."""
    if isinstance(value, bool):
        raise ValueError("Boolean values are not allowed for numeric CISPO config fields.")
    return value


class CispoConfig(StrictModel):
    """Validated settings for Clipped Importance Sampling Policy Optimization (CISPO).

    The lower importance-ratio bound is ``max(0.0, 1.0 - clip_eps_low)`` so setting
    ``clip_eps_low >= 1.0`` disables lower-bound clipping per MiniMax-M1.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    group_size: int = Field(default=8, ge=2)
    clip_eps_low: float = Field(default=1.0, ge=0.0)
    clip_eps_high: float = Field(default=0.28, gt=0.0)
    kl_coeff: float = Field(default=0.0, ge=0.0)
    adv_eps: float = Field(default=1e-6, gt=0.0)
    fp32_lm_head: bool = True
    grad_clip_norm: float = Field(default=1.0, ge=0.0)
    seed: int = 42

    @field_validator(
        "group_size",
        "clip_eps_low",
        "clip_eps_high",
        "kl_coeff",
        "adv_eps",
        "grad_clip_norm",
        "seed",
        mode="before",
    )
    @classmethod
    def _reject_numeric_bools(cls, value: Any) -> Any:
        """Disallow bool instances for all numeric CISPO hyperparameters."""
        return _reject_bool(value)
