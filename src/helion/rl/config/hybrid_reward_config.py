"""Strict Pydantic configuration for verifiable ORM and hybrid GenRM rewards."""

import math

from pydantic import ConfigDict, Field, field_validator

from helion.core.strict_model import StrictModel


class HybridRewardConfig(StrictModel):
    """Validated settings controlling verifiable ORM gating and open-ended rubric judges."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    require_format: bool = True
    code_timeout_sec: float = Field(default=2.0)
    open_ended_kl_beta: float = Field(default=0.03)
    rubric_weights: dict[str, float] = Field(
        default_factory=lambda: {"helpfulness": 0.4, "safety": 0.4, "clarity": 0.2}
    )
    strict_binary_verifiable: bool = True

    @field_validator("code_timeout_sec", "open_ended_kl_beta", mode="before")
    @classmethod
    def _reject_bool_numbers(cls, value: object) -> object:
        """Reject boolean values where numeric floats are required."""
        if isinstance(value, bool):
            raise ValueError(f"Expected numeric float, got bool ({value!r}).")
        return value

    @field_validator("code_timeout_sec")
    @classmethod
    def _validate_timeout(cls, value: float) -> float:
        """Ensure code execution timeout is strictly positive and finite."""
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"code_timeout_sec must be finite and > 0, got {value!r}.")
        return value

    @field_validator("open_ended_kl_beta")
    @classmethod
    def _validate_kl_beta(cls, value: float) -> float:
        """Ensure open-ended KL penalty coefficient is non-negative and finite."""
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"open_ended_kl_beta must be finite and >= 0, got {value!r}.")
        return value

    @field_validator("rubric_weights", mode="before")
    @classmethod
    def _validate_rubric_weights(cls, value: object) -> dict[str, float]:
        """Ensure rubric weights are non-empty, non-bool, finite, positive, and sum > 0."""
        if not isinstance(value, dict) or not value:
            raise ValueError("rubric_weights must be a non-empty mapping of name -> weight.")
        parsed: dict[str, float] = {}
        for key, weight in value.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"Rubric key must be a non-empty string, got {key!r}.")
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise ValueError(
                    f"Rubric weight for {key!r} must be numeric (not bool), got {weight!r}."
                )
            numeric = float(weight)
            if not math.isfinite(numeric) or numeric <= 0.0:
                raise ValueError(
                    f"Rubric weight for {key!r} must be finite and > 0, got {weight!r}."
                )
            parsed[key] = numeric
        if sum(parsed.values()) <= 0.0:
            raise ValueError("rubric_weights must sum to a strictly positive value.")
        return parsed
