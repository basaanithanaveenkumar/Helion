"""Configuration model for periodic background Hugging Face run uploads."""

from pydantic import BaseModel, ConfigDict, Field


class HfSyncConfig(BaseModel):
    """Settings for pushing an experiment's ``output_dir`` to Hugging Face on a timer."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    repo_id: str | None = None
    interval_hours: float = Field(default=2.0, gt=0.0)
    private: bool = True
    path_in_repo: str | None = None
