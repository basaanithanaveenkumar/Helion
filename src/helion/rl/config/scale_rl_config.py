"""Strict Pydantic configuration for ScaleRL fitting and 5-stage frontier post-training."""

import math
from typing import Any

from pydantic import ConfigDict, Field, field_validator, model_validator

from helion.core.strict_model import StrictModel

DEFAULT_FRONTIER_STAGES: tuple[str, ...] = (
    "cold_start_sft",
    "online_rlvr",
    "multiturn_agentic",
    "hybrid_alignment",
    "opd_consolidation",
)


class ScaleRlConfig(StrictModel):
    """Validated settings for ScaleRL scaling-law fits and frontier stage orchestration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    r0_min: float = Field(default=0.0, ge=0.0, lt=1.0)
    max_fit_steps: int = Field(default=500, ge=1)
    fit_lr: float = Field(default=0.05, gt=0.0)
    stages: tuple[str, ...] = Field(default=DEFAULT_FRONTIER_STAGES)
    rlvr_max_kl_coeff: float = Field(default=0.01, ge=0.0)
    alignment_kl_beta: float = Field(default=0.03, ge=0.0)
    seed: int = 42

    @field_validator("r0_min", "fit_lr", "rlvr_max_kl_coeff", "alignment_kl_beta", mode="before")
    @classmethod
    def _reject_bool_float(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Numeric float fields must not be bool.")
        if isinstance(value, (int, float)) and not math.isfinite(float(value)):
            raise ValueError("Numeric float fields must be finite.")
        return value

    @field_validator("r0_min", "fit_lr", "rlvr_max_kl_coeff", "alignment_kl_beta", mode="after")
    @classmethod
    def _validate_finite_float(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Numeric float fields must be finite.")
        return value

    @field_validator("max_fit_steps", "seed", mode="before")
    @classmethod
    def _reject_bool_int(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Numeric int fields must not be bool.")
        return value

    @model_validator(mode="after")
    def _validate_stages(self) -> "ScaleRlConfig":
        if not self.stages:
            raise ValueError("stages must be a non-empty tuple of stage names.")
        if any(not isinstance(s, str) or not s.strip() for s in self.stages):
            raise ValueError("Every stage name must be a non-empty, non-blank string.")
        if len(set(self.stages)) != len(self.stages):
            raise ValueError("stages must contain unique stage names with no duplicates.")
        return self
