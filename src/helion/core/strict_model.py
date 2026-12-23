"""Strict Pydantic base model forbidding unknown configuration keys."""

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """Base model for validated YAML configs that rejects unknown fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)
