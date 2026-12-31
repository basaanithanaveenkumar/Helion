"""Strict configuration model for optional DeepSeek-V3 style MTP extension."""

import math
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from helion.core.strict_model import StrictModel

DeepSeekMtpVariant = Literal["chained", "looped"]


class DeepSeekMtpConfig(StrictModel):
    """Configures an opt-in DeepSeek-V3 MTP head attached on top of an existing LM trunk."""

    variant: DeepSeekMtpVariant = "chained"
    num_offsets: int | None = None
    ffn_hidden_dim: int | None = None
    loop_counts: list[int] | None = None
    loss_coeff: float = Field(default=0.3, ge=0.0)
    use_qk_norm: bool = True
    norm_eps: float = Field(default=1e-6, gt=0.0)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    use_bias: bool = False
    use_fused_projections: bool = True

    def resolved_num_offsets(self) -> int:
        """Return effective ``num_offsets`` (5 for ``chained``, 4 for ``looped`` when unset)."""
        if self.num_offsets is not None:
            return self.num_offsets
        return 4 if self.variant == "looped" else 5

    def resolved_ffn_hidden_dim(self) -> int:
        """Return effective MTP ``ffn_hidden_dim`` (4096 chained, 8192 looped when unset)."""
        if self.ffn_hidden_dim is not None:
            return self.ffn_hidden_dim
        return 8192 if self.variant == "looped" else 4096

    def resolved_loop_counts(self) -> list[int]:
        """Return per-offset loop counts (``[1]*n`` chained, ``[2..n+1]`` looped when unset)."""
        n = self.resolved_num_offsets()
        if self.loop_counts is not None:
            return list(self.loop_counts)
        return [i + 2 for i in range(n)] if self.variant == "looped" else [1] * n

    @field_validator("num_offsets", "ffn_hidden_dim", mode="before")
    @classmethod
    def _reject_bool_int(cls, value: Any) -> Any:
        """Reject bool values before Pydantic coerces them to int."""
        if isinstance(value, bool):
            raise ValueError(f"Expected positive int (not bool), got {value!r}.")
        return value

    @field_validator("loop_counts", mode="before")
    @classmethod
    def _reject_bool_loop_counts(cls, value: Any) -> Any:
        """Reject bool entries inside loop_counts before Pydantic coerces them to int."""
        if isinstance(value, list):
            for item in value:
                if isinstance(item, bool):
                    raise ValueError(f"loop_counts entries must be int (not bool), got {item!r}.")
        return value

    @model_validator(mode="after")
    def _validate_fields(self) -> "DeepSeekMtpConfig":
        """Validate finite floats, positive non-bool ints, and ``loop_counts`` length."""
        if not math.isfinite(self.loss_coeff):
            raise ValueError(f"loss_coeff must be finite, got {self.loss_coeff!r}.")
        if not math.isfinite(self.norm_eps) or self.norm_eps <= 0.0:
            raise ValueError(f"norm_eps must be finite and > 0, got {self.norm_eps!r}.")
        if not math.isfinite(self.dropout):
            raise ValueError(f"dropout must be finite, got {self.dropout!r}.")
        raw_offsets = self.__dict__.get("num_offsets")
        if raw_offsets is not None:
            if isinstance(raw_offsets, bool) or not isinstance(raw_offsets, int) or raw_offsets < 1:
                raise ValueError(f"num_offsets must be int >= 1 (not bool), got {raw_offsets!r}.")
        raw_ffn = self.__dict__.get("ffn_hidden_dim")
        if raw_ffn is not None:
            if isinstance(raw_ffn, bool) or not isinstance(raw_ffn, int) or raw_ffn < 1:
                raise ValueError(f"ffn_hidden_dim must be int >= 1 (not bool), got {raw_ffn!r}.")
        raw_loops = self.__dict__.get("loop_counts")
        if raw_loops is not None:
            expected_n = self.resolved_num_offsets()
            if len(raw_loops) != expected_n:
                raise ValueError(
                    f"loop_counts length {len(raw_loops)} must match num_offsets={expected_n}."
                )
            for item in raw_loops:
                if isinstance(item, bool) or not isinstance(item, int) or item < 1:
                    raise ValueError(
                        f"loop_counts entries must be int >= 1 (not bool), got {item!r}."
                    )
        return self
