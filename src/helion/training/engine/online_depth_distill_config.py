"""Strict Pydantic configuration for online depth self-distillation during pretraining."""

from typing import Literal

from pydantic import ConfigDict, Field, StrictInt, model_validator

from helion.core.strict_model import StrictModel


class OnlineDepthDistillConfig(StrictModel):
    """Configures opt-in online ``teacher_loops -> student_loops`` self-distillation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    schedule_mode: Literal["every_step", "every_n_steps", "cooldown_only"] = "every_n_steps"
    every_n_steps: int = Field(default=20, ge=1)
    start_step: int | None = Field(default=None, ge=0)
    student_loops: int = Field(default=1, ge=1)
    teacher_loops: int = Field(default=8, ge=1)
    compare_loops: list[StrictInt] = Field(default_factory=lambda: [1, 2, 4, 6, 8])
    min_loss_improvement_pct: float = Field(default=5.0, ge=0.0, lt=100.0)
    min_ppl_improvement_pct: float = Field(default=15.0, ge=0.0, lt=100.0)
    kl_mode: Literal["forward", "reverse"] = "forward"
    temperature: float = Field(default=1.0, gt=0.0)
    distill_weight: float = Field(default=0.5, ge=0.0)
    keep_student_ce: bool = True
    chunk_size: int = Field(default=1024, ge=1)

    @model_validator(mode="after")
    def _validate_loops(self) -> "OnlineDepthDistillConfig":
        """Ensure teacher is strictly deeper than student and both are in ``compare_loops``."""
        if self.teacher_loops <= self.student_loops:
            raise ValueError(
                f"teacher_loops ({self.teacher_loops}) must be strictly greater than "
                f"student_loops ({self.student_loops})."
            )
        if len(self.compare_loops) < 2:
            raise ValueError(
                f"compare_loops must contain at least 2 depths, got {self.compare_loops}."
            )
        if any(k < 1 for k in self.compare_loops):
            raise ValueError(
                f"compare_loops must contain integers >= 1, got {self.compare_loops}."
            )
        if len(set(self.compare_loops)) != len(self.compare_loops):
            raise ValueError(
                f"compare_loops must not contain duplicates, got {self.compare_loops}."
            )
        if self.student_loops not in self.compare_loops:
            raise ValueError(
                f"student_loops ({self.student_loops}) must be included in "
                f"compare_loops ({self.compare_loops})."
            )
        if self.teacher_loops not in self.compare_loops:
            raise ValueError(
                f"teacher_loops ({self.teacher_loops}) must be included in "
                f"compare_loops ({self.compare_loops})."
            )
        return self
