"""Configuration model for progressive layer-by-layer training."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ProgressiveLayerConfig(BaseModel):
    """Hyperparameters for bottom-up atomic-block progressive layer training."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    granularity: Literal["auto", "macro", "layer"] = "auto"
    steps_per_stage: int = Field(default=10000, ge=1)
    upper_sample_fraction: float = Field(default=0.1, ge=0.0, le=1.0)
    sample_interval_steps: int = Field(default=100, ge=1)
    min_upper_sampled: int = Field(default=1, ge=0)
    freeze_embeddings: bool = False
    freeze_head: bool = False
    seed: int | None = None
