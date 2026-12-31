"""Strict configuration model for optional DeepSeek-V3 style MTP extension."""

import math
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from helion.core.strict_model import StrictModel

DeepSeekMtpVariant = Literal["chained", "looped", "elr_looped", "elr_chained"]


def _check_positive_int(name: str, value: Any) -> None:
    """Raise ``ValueError`` if ``value`` is a bool, non-int, or less than 1."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be int >= 1 (not bool), got {value!r}.")


class DeepSeekMtpConfig(StrictModel):
    """Configures an opt-in DeepSeek-V3 MTP head attached on top of an existing LM trunk."""

    variant: DeepSeekMtpVariant = "elr_looped"
    num_offsets: int | None = None
    ffn_hidden_dim: int | None = None
    num_layers_per_stage: int | None = None
    loop_counts: list[int] | None = None
    loss_coeff: float = Field(default=0.3, ge=0.0)
    use_qk_norm: bool = True
    norm_eps: float = Field(default=1e-6, gt=0.0)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    use_bias: bool = False
    use_fused_projections: bool = True
    d_cond: int = 256
    low_rank: int = 256
    entry_shift: bool = True
    loop1_scale: float = Field(default=1.0, gt=0.0)

    def is_shared_weights(self) -> bool:
        """Return True for shared-block looped variants (``looped``, ``elr_looped``)."""
        return self.variant in ("looped", "elr_looped")

    def uses_elr(self) -> bool:
        """Return True for ELR-conditioned variants (``elr_looped``, ``elr_chained``)."""
        return self.variant in ("elr_looped", "elr_chained")

    def resolved_num_offsets(self) -> int:
        """Return effective ``num_offsets`` (4 shared/looped, 5 unrolled/chained when unset)."""
        if self.num_offsets is not None:
            return self.num_offsets
        return 4 if self.is_shared_weights() else 5

    def resolved_ffn_hidden_dim(self) -> int:
        """Return effective MTP ``ffn_hidden_dim`` (8192 for all 4 variants when unset)."""
        if self.ffn_hidden_dim is not None:
            return self.ffn_hidden_dim
        return 8192

    def resolved_num_layers_per_stage(self) -> int:
        """Return effective layers per stage (2 shared/looped, 1 unrolled/chained when unset)."""
        if self.num_layers_per_stage is not None:
            return self.num_layers_per_stage
        return 2 if self.is_shared_weights() else 1

    def resolved_loop_counts(self) -> list[int]:
        """Return per-offset loop counts (``[2..n+1]`` shared/looped, ``[1]*n`` unrolled)."""
        n = self.resolved_num_offsets()
        if self.loop_counts is not None:
            return list(self.loop_counts)
        return [i + 2 for i in range(n)] if self.is_shared_weights() else [1] * n

    @field_validator(
        "num_offsets", "ffn_hidden_dim", "num_layers_per_stage", "d_cond", "low_rank", mode="before"
    )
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
        if not math.isfinite(self.loop1_scale) or self.loop1_scale <= 0.0:
            raise ValueError(f"loop1_scale must be finite and > 0, got {self.loop1_scale!r}.")
        for field_name in ("num_offsets", "ffn_hidden_dim", "num_layers_per_stage"):
            raw_val = self.__dict__.get(field_name)
            if raw_val is not None:
                _check_positive_int(field_name, raw_val)
        _check_positive_int("d_cond", self.__dict__.get("d_cond"))
        _check_positive_int("low_rank", self.__dict__.get("low_rank"))
        raw_loops = self.__dict__.get("loop_counts")
        if raw_loops is not None:
            expected_n = self.resolved_num_offsets()
            if len(raw_loops) != expected_n:
                raise ValueError(
                    f"loop_counts length {len(raw_loops)} must match num_offsets={expected_n}."
                )
            for item in raw_loops:
                _check_positive_int("loop_counts entries", item)
        return self
