"""Strict configuration model for dynamic loop-depth (k) loss weighting."""

import math
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from helion.core.strict_model import StrictModel

LoopDepthWeightMode = Literal["proportional", "linear_offset", "endpoint", "custom_map"]


class LoopDepthLossWeightConfig(StrictModel):
    """Hyperparameters controlling dynamic per-loop-depth loss weighting.

    Disabled by default (``enabled=False``) so existing training configs remain bit-exact.

    Modes:
        - ``proportional``: ``base_weight`` for ``k == 1``, else
          ``base_weight + step_increment * k`` (e.g. ``k=1->1.0, k=2->1.2, k=8->1.8``).
        - ``linear_offset``: ``base_weight + step_increment * (k - 1)``
          (e.g. ``k=1->1.0, k=2->1.1, k=8->1.7``).
        - ``endpoint``: ``base_weight + max_bonus * (k - 1) / (k_max - 1)``
          (``k=1->1.0, k=k_max->1.8`` when ``max_bonus=0.80``).
        - ``custom_map``: explicit lookup from ``custom_weights[k]``; raises ``KeyError``
          for any loop depth absent from ``custom_weights``.
    """

    enabled: bool = False
    mode: LoopDepthWeightMode = "proportional"
    base_weight: float = Field(default=1.0, gt=0.0)
    step_increment: float = Field(default=0.10, ge=0.0)
    max_bonus: float = Field(default=0.80, ge=0.0)
    custom_weights: dict[int, float] | None = None
    normalize_across_step: bool = False
    scale_aux_losses: bool = False
    scale_mtp_loss: bool = True

    @field_validator("custom_weights", mode="before")
    @classmethod
    def _reject_non_int_keys(cls, value: Any) -> Any:
        """Reject bool and non-int keys before Pydantic coerces them to int."""
        if value is None:
            return None
        if not isinstance(value, dict):
            raise ValueError("custom_weights must be a mapping of int -> float.")
        for key in value:
            if isinstance(key, bool) or not isinstance(key, int):
                raise ValueError(
                    f"custom_weights keys must be positive integers (not bool), got {key!r}."
                )
        return value

    @model_validator(mode="after")
    def _validate_fields(self) -> "LoopDepthLossWeightConfig":
        """Validate finite float bounds and ``custom_weights`` consistency."""
        for field_name in ("base_weight", "step_increment", "max_bonus"):
            val = getattr(self, field_name)
            if not math.isfinite(val):
                raise ValueError(f"{field_name} must be finite, got {val!r}.")
        if self.mode == "custom_map" and self.custom_weights is None:
            raise ValueError("custom_weights must be set when mode='custom_map'.")
        if self.custom_weights is not None:
            if not self.custom_weights:
                raise ValueError("custom_weights must not be empty when set.")
            for key, weight in self.custom_weights.items():
                if isinstance(key, bool) or key < 1:
                    raise ValueError(f"custom_weights key must be an int >= 1, got {key!r}.")
                if not math.isfinite(weight) or weight <= 0.0:
                    raise ValueError(
                        f"custom_weights[{key}] must be a finite float > 0, got {weight!r}."
                    )
        return self
