"""Strict Pydantic configuration for LoopRPT latent RL (arXiv:2603.19714)."""

from typing import Any

from pydantic import ConfigDict, Field, field_validator

from helion.core.strict_model import StrictModel


class LoopRptConfig(StrictModel):
    """Validated settings for latent Gaussian exploration, EMA teacher, and exit regularization."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    group_size: int = Field(default=8, ge=2)
    num_loops: int = Field(default=4, ge=1)
    noise_std: float = Field(default=0.05, gt=0.0)
    ema_tau: float = Field(default=0.999, ge=0.0, le=1.0)
    clip_eps_low: float = Field(default=0.2, gt=0.0, lt=1.0)
    clip_eps_high: float = Field(default=0.28, gt=0.0, lt=1.0)
    exit_entropy_coeff: float = Field(default=0.01, ge=0.0)
    exit_kl_beta: float = Field(default=0.15, ge=0.0)
    exit_smooth_eps: float = Field(default=0.05, ge=0.0, le=1.0)
    grad_clip_norm: float = Field(default=1.0, ge=0.0)
    seed: int = 42

    @field_validator(
        "group_size",
        "num_loops",
        "noise_std",
        "ema_tau",
        "clip_eps_low",
        "clip_eps_high",
        "exit_entropy_coeff",
        "exit_kl_beta",
        "exit_smooth_eps",
        "grad_clip_norm",
        "seed",
        mode="before",
    )
    @classmethod
    def _reject_bool(cls, value: Any) -> Any:
        """Reject Python booleans passed into numeric configuration fields."""
        if isinstance(value, bool):
            raise ValueError("Boolean values are not allowed for numeric fields.")
        return value
