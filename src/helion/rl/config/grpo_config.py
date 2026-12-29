"""Strict Pydantic configuration for Dory2.0-style RLVR/GRPO post-training."""

from pydantic import ConfigDict, Field, model_validator

from helion.core.strict_model import StrictModel


class GrpoConfig(StrictModel):
    """Validated settings for GRPO with Dory2.0 loop-split and difficulty curriculum."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    group_size: int = Field(default=8, ge=2)
    clip_eps: float = Field(default=0.2, gt=0.0, lt=1.0)
    kl_coeff: float = Field(default=0.01, ge=0.0)
    adv_eps: float = Field(default=1e-6, gt=0.0)
    # Dory2.0 default loop allocation across k=(4, 3, 2, 1): 4:1:1:1.
    loop_split_weights: dict[int, int] = Field(
        default_factory=lambda: {4: 4, 3: 1, 2: 1, 1: 1}
    )
    curriculum_enabled: bool = True
    difficulty_min: float = Field(default=0.1, ge=0.0, le=1.0)
    difficulty_max: float = Field(default=0.9, ge=0.0, le=1.0)
    difficulty_ema_alpha: float = Field(default=0.2, gt=0.0, le=1.0)
    grad_clip_norm: float = Field(default=1.0, ge=0.0)
    seed: int = 42

    @model_validator(mode="after")
    def _validate_ranges(self) -> "GrpoConfig":
        if not self.loop_split_weights or any(
            k < 1 or w <= 0 for k, w in self.loop_split_weights.items()
        ):
            raise ValueError(
                "loop_split_weights must map positive loop counts to positive weights."
            )
        if self.difficulty_min >= self.difficulty_max:
            raise ValueError(
                f"difficulty_min ({self.difficulty_min}) must be < "
                f"difficulty_max ({self.difficulty_max})."
            )
        return self
