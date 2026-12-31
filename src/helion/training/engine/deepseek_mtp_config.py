"""Strict configuration model for optional DeepSeek-V3 style MTP extension."""

import math
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from helion.core.strict_model import StrictModel

DeepSeekMtpVariant = Literal["chained", "looped", "elr_looped", "elr_chained", "elr_looped_moe"]


def _check_positive_int(name: str, value: Any) -> None:
    """Raise ``ValueError`` if ``value`` is a bool, non-int, or less than 1."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be int >= 1 (not bool), got {value!r}.")


def _check_nonneg_int(name: str, value: Any) -> None:
    """Raise ``ValueError`` if ``value`` is a bool, non-int, or less than 0."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be int >= 0 (not bool), got {value!r}.")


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
    offset_dim: int | None = None
    offset_emb_dim: int = 128
    num_routed_experts: int | None = None
    num_shared_experts: int | None = None
    top_k: int | None = None
    expert_hidden_dim: int | None = None

    def is_shared_weights(self) -> bool:
        """Return True for shared-block looped variants."""
        return self.variant in ("looped", "elr_looped", "elr_looped_moe")

    def uses_elr(self) -> bool:
        """Return True for ELR-conditioned variants."""
        return self.variant in ("elr_looped", "elr_chained", "elr_looped_moe")

    def uses_moe(self) -> bool:
        """Return True for MoE MTP variants."""
        return self.variant == "elr_looped_moe"

    def resolved_num_offsets(self) -> int:
        """Return effective ``num_offsets`` (4 shared/looped, 5 unrolled/chained when unset)."""
        return self.num_offsets if self.num_offsets is not None else (4 if self.is_shared_weights() else 5)  # noqa: E501

    def resolved_ffn_hidden_dim(self) -> int:
        """Return effective MTP ``ffn_hidden_dim`` (8192 for all variants when unset)."""
        return self.ffn_hidden_dim if self.ffn_hidden_dim is not None else 8192

    def resolved_num_layers_per_stage(self) -> int:
        """Return effective layers per stage (2 shared/looped, 1 unrolled/chained when unset)."""
        return self.num_layers_per_stage if self.num_layers_per_stage is not None else (2 if self.is_shared_weights() else 1)  # noqa: E501

    def resolved_loop_counts(self) -> list[int]:
        """Return per-offset loop counts (``[2..n+1]`` shared/looped, ``[1]*n`` unrolled)."""
        n = self.resolved_num_offsets()
        if self.loop_counts is not None:
            return list(self.loop_counts)
        return [i + 2 for i in range(n)] if self.is_shared_weights() else [1] * n

    def resolved_offset_dim(self) -> int:
        """Return effective offset conditioning dim (512 for MoE, 0 otherwise when unset)."""
        return self.offset_dim if self.offset_dim is not None else (512 if self.uses_moe() else 0)

    def resolved_num_routed_experts(self) -> int:
        """Return effective routed expert count (default 8)."""
        return self.num_routed_experts if self.num_routed_experts is not None else 8

    def resolved_num_shared_experts(self) -> int:
        """Return effective shared expert count (default 1)."""
        return self.num_shared_experts if self.num_shared_experts is not None else 1

    def resolved_top_k(self) -> int:
        """Return effective router top-k experts per token (default 2)."""
        return self.top_k if self.top_k is not None else 2

    def resolved_expert_hidden_dim(self) -> int:
        """Return effective expert SwiGLU hidden dim (default 1024)."""
        return self.expert_hidden_dim if self.expert_hidden_dim is not None else 1024

    @field_validator(
        "num_offsets", "ffn_hidden_dim", "num_layers_per_stage", "d_cond", "low_rank",
        "offset_dim", "offset_emb_dim", "num_routed_experts", "num_shared_experts",
        "top_k", "expert_hidden_dim", mode="before",
    )
    @classmethod
    def _reject_bool_int(cls, value: Any) -> Any:
        """Reject bool values before Pydantic coerces them to int."""
        if isinstance(value, bool):
            raise ValueError(f"Expected int (not bool), got {value!r}.")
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
        """Validate finite floats, integer ranges, MoE bounds, and ``loop_counts`` length."""
        for fname, val in (
            ("loss_coeff", self.loss_coeff), ("norm_eps", self.norm_eps),
            ("dropout", self.dropout), ("loop1_scale", self.loop1_scale),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{fname} must be finite, got {val!r}.")
        if self.norm_eps <= 0.0 or self.loop1_scale <= 0.0:
            raise ValueError("norm_eps and loop1_scale must be > 0.")
        for fname in (
            "num_offsets", "ffn_hidden_dim", "num_layers_per_stage",
            "num_routed_experts", "top_k", "expert_hidden_dim",
        ):
            if (raw_val := self.__dict__.get(fname)) is not None:
                _check_positive_int(fname, raw_val)
        for fname in ("offset_dim", "num_shared_experts"):
            if (raw_val := self.__dict__.get(fname)) is not None:
                _check_nonneg_int(fname, raw_val)
        for fname in ("d_cond", "low_rank", "offset_emb_dim"):
            _check_positive_int(fname, self.__dict__.get(fname))
        if self.offset_emb_dim < 2 or self.offset_emb_dim % 2 != 0:
            raise ValueError(f"offset_emb_dim must be an even int >= 2, got {self.offset_emb_dim!r}.")  # noqa: E501
        if self.resolved_top_k() > self.resolved_num_routed_experts():
            raise ValueError(
                f"top_k ({self.resolved_top_k()}) must be <= "
                f"num_routed_experts ({self.resolved_num_routed_experts()})."
            )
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
