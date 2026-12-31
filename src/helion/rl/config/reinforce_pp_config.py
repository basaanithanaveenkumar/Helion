"""Strict Pydantic configuration for REINFORCE++ and RLOO post-training."""

from typing import Any, Literal

from pydantic import ConfigDict, Field, field_validator

from helion.core.strict_model import StrictModel

_NUMERIC_FIELDS = (
    "group_size",
    "clip_eps",
    "kl_coeff",
    "reward_clip",
    "adv_eps",
    "grad_clip_norm",
    "seed",
)


class ReinforcePpConfig(StrictModel):
    """Validated settings for REINFORCE++ (arXiv:2501.03262) and RLOO (arXiv:2402.14740)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["reinforce_pp", "rloo"] = "reinforce_pp"
    group_size: int = Field(default=4, ge=2)
    clip_eps: float = Field(default=0.2, gt=0.0, lt=1.0)
    kl_coeff: float = Field(default=0.01, ge=0.0)
    global_adv_norm: bool = True
    reward_clip: float = Field(default=10.0, ge=0.0)
    adv_eps: float = Field(default=1e-6, gt=0.0)
    grad_clip_norm: float = Field(default=1.0, ge=0.0)
    seed: int = 42

    @field_validator(*_NUMERIC_FIELDS, mode="before")
    @classmethod
    def _reject_bool_numbers(cls, value: Any) -> Any:
        """Reject boolean values passed where numeric config fields are expected."""
        if isinstance(value, bool):
            raise ValueError(f"Boolean value {value!r} is not allowed for a numeric field.")
        return value
