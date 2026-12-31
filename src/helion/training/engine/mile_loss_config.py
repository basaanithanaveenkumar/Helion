"""Strict configuration model for opt-in MiLe entropy-weighted loss on NTP and/or MTP."""

import math
from typing import Any

from pydantic import Field, field_validator, model_validator

from helion.core.strict_model import StrictModel


class MiLeLossConfig(StrictModel):
    """Hyperparameters for opt-in MiLe Loss (``arXiv:2310.19531v8``).

    Disabled by default (``enabled=False``) so existing Cross-Entropy runs stay bit-exact.
    """

    enabled: bool = False
    apply_to_ntp: bool = True
    apply_to_mtp: bool = False
    gamma: float = Field(default=1.0, ge=0.0)
    mtp_gamma: float | None = Field(default=None, ge=0.0)
    detach_entropy: bool = True
    normalize_weights: bool = False
    chunk_size: int = Field(default=1024, ge=1)

    def is_ntp_enabled(self) -> bool:
        """Return True when MiLe Loss is active for next-token prediction (NTP)."""
        return self.enabled and self.apply_to_ntp

    def is_mtp_enabled(self) -> bool:
        """Return True when MiLe Loss is active for multi-token prediction (MTP)."""
        return self.enabled and self.apply_to_mtp

    def resolved_mtp_gamma(self) -> float:
        """Return ``mtp_gamma`` when set, else fall back to ``gamma``."""
        return float(self.mtp_gamma) if self.mtp_gamma is not None else float(self.gamma)

    @field_validator("gamma", "mtp_gamma", "chunk_size", mode="before")
    @classmethod
    def _reject_bool_numeric(cls, value: Any) -> Any:
        """Reject bool values before Pydantic coerces them to int or float."""
        if isinstance(value, bool):
            raise ValueError(f"Expected numeric value (not bool), got {value!r}.")
        return value

    @model_validator(mode="after")
    def _validate_fields(self) -> "MiLeLossConfig":
        """Validate finite bounds, non-bool ints, and target selection when enabled."""
        if not math.isfinite(self.gamma) or self.gamma < 0.0:
            raise ValueError(f"gamma must be finite and >= 0, got {self.gamma!r}.")
        if self.mtp_gamma is not None and (
            not math.isfinite(self.mtp_gamma) or self.mtp_gamma < 0.0
        ):
            raise ValueError(f"mtp_gamma must be finite and >= 0, got {self.mtp_gamma!r}.")
        raw_chunk = self.__dict__.get("chunk_size")
        if isinstance(raw_chunk, bool) or not isinstance(raw_chunk, int) or raw_chunk < 1:
            raise ValueError(f"chunk_size must be int >= 1 (not bool), got {raw_chunk!r}.")
        if self.enabled and not self.apply_to_ntp and not self.apply_to_mtp:
            raise ValueError(
                "When mile_loss.enabled=True, at least one of apply_to_ntp or apply_to_mtp "
                "must be True."
            )
        return self
