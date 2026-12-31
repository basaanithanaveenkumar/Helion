"""Strict Pydantic configuration for OPD/GKD and Multi-Domain OPD (MOPD)."""

import math
from typing import Any, Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from helion.core.strict_model import StrictModel

OpdMode = Literal["reverse_kl_advantage", "gkd_jsd", "forward_kl"]


def _reject_bool(value: Any, field_name: str) -> Any:
    """Reject Python bool values where numeric configuration fields are expected."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be numeric, not bool.")
    return value


class OpdConfig(StrictModel):
    """Validated settings for On-Policy Distillation (OPD/GKD) and MOPD steps."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: OpdMode = "reverse_kl_advantage"
    jsd_beta: float = Field(default=0.5, gt=0.0, lt=1.0)
    clip_eps: float = Field(default=0.2, gt=0.0, lt=1.0)
    use_clipping: bool = False
    temperature: float = Field(default=1.0, gt=0.0)
    domain_weights: dict[str, float] = Field(
        default_factory=lambda: {"math": 1.0, "code": 1.0, "chat": 1.0}
    )
    grad_clip_norm: float = Field(default=1.0, ge=0.0)
    seed: int = 42

    @field_validator("jsd_beta", "clip_eps", "temperature", "grad_clip_norm", "seed", mode="before")
    @classmethod
    def _validate_not_bool(cls, value: Any, info: Any) -> Any:
        return _reject_bool(value, str(info.field_name))

    @field_validator("domain_weights", mode="before")
    @classmethod
    def _validate_domain_weights_not_bool(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        for domain, weight in value.items():
            _reject_bool(weight, f"domain_weights[{domain!r}]")
        return value

    @model_validator(mode="after")
    def _validate_ranges(self) -> "OpdConfig":
        if not self.domain_weights:
            raise ValueError("domain_weights must be a non-empty mapping.")
        for domain, weight in self.domain_weights.items():
            if not math.isfinite(weight) or weight <= 0.0:
                raise ValueError(
                    f"domain_weights[{domain!r}] must be finite and > 0, got {weight}."
                )
        return self
