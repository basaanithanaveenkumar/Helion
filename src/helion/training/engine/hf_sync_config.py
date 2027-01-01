"""Configuration model for periodic background Hugging Face run uploads."""

from pydantic import BaseModel, ConfigDict, Field


class HfSyncConfig(BaseModel):
    """Settings for pushing an experiment's ``output_dir`` to Hugging Face on a timer."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    repo_id: str | None = "basaanithanaveenkumar/helion"
    interval_hours: float = Field(default=2.0, gt=0.0)
    push_on_best: bool = True
    push_on_save: bool = True
    private: bool = False
    path_in_repo: str | None = None
    allow_patterns: list[str] = Field(
        default_factory=lambda: [
            "latest.pt",
            "best_*.pt",
            "dataloader_state.json",
            "*.yaml",
            "tb/**",
        ]
    )
