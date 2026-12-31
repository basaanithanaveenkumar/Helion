"""Strict Pydantic configuration for Search-R1 multi-turn agentic RL post-training."""

from typing import Any

from pydantic import ConfigDict, Field, field_validator, model_validator

from helion.core.strict_model import StrictModel


class AgenticRlConfig(StrictModel):
    """Validated settings for multi-turn agentic RL with observation loss masking."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    group_size: int = Field(default=8, ge=2)
    max_turns: int = Field(default=6, ge=1)
    mask_observation_tokens: bool = True
    clip_eps_low: float = Field(default=0.2, gt=0.0, lt=1.0)
    clip_eps_high: float = Field(default=0.28, gt=0.0, lt=1.0)
    kl_coeff: float = Field(default=0.0, ge=0.0)
    adv_eps: float = Field(default=1e-6, gt=0.0)
    tool_call_start: str = "<tool_call>"
    tool_call_end: str = "</tool_call>"
    tool_response_start: str = "<tool_response>"
    tool_response_end: str = "</tool_response>"
    answer_start: str = "<answer>"
    answer_end: str = "</answer>"
    grad_clip_norm: float = Field(default=1.0, ge=0.0)
    seed: int = 42

    @field_validator(
        "group_size",
        "max_turns",
        "clip_eps_low",
        "clip_eps_high",
        "kl_coeff",
        "adv_eps",
        "grad_clip_norm",
        "seed",
        mode="before",
    )
    @classmethod
    def _reject_bool(cls, value: Any) -> Any:
        """Reject boolean values passed to numeric fields."""
        if isinstance(value, bool):
            raise ValueError("Boolean values are not allowed for numeric fields.")
        return value

    @model_validator(mode="after")
    def _validate_tags(self) -> "AgenticRlConfig":
        """Ensure all delimiter tags are non-empty strings."""
        tags = {
            "tool_call_start": self.tool_call_start,
            "tool_call_end": self.tool_call_end,
            "tool_response_start": self.tool_response_start,
            "tool_response_end": self.tool_response_end,
            "answer_start": self.answer_start,
            "answer_end": self.answer_end,
        }
        for name, value in tags.items():
            if not value or not value.strip():
                raise ValueError(f"Tag '{name}' must be a non-empty string.")
        return self
