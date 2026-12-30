"""Discovers and validates row-split boundaries for fused QKV and SwiGLU projections."""

import torch.nn as nn
from torch import Tensor


class FusedParamSplits:
    """Maps fused projection ``weight`` parameter IDs to component row-slice tuples."""

    @staticmethod
    def _record_qkv(mod: nn.Module, splits: dict[int, tuple[int, ...]]) -> None:
        proj = getattr(mod, "qkv_projection", None)
        weight = getattr(proj, "weight", None)
        model_dim = getattr(mod, "model_dim", None)
        kv_dim = getattr(mod, "kv_dim", None)
        if (
            isinstance(weight, nn.Parameter)
            and isinstance(model_dim, int)
            and isinstance(kv_dim, int)
            and model_dim > 0
            and kv_dim > 0
            and weight.ndim == 2
            and weight.shape[0] == model_dim + 2 * kv_dim
        ):
            splits[id(weight)] = (model_dim, kv_dim, kv_dim)

    @staticmethod
    def _record_gate_up(mod: nn.Module, splits: dict[int, tuple[int, ...]]) -> None:
        proj = getattr(mod, "gate_up", None)
        weight = getattr(proj, "weight", None)
        hidden_dim = getattr(mod, "hidden_dim", None)
        if (
            isinstance(weight, nn.Parameter)
            and isinstance(hidden_dim, int)
            and hidden_dim > 0
            and weight.ndim == 2
            and weight.shape[0] == 2 * hidden_dim
        ):
            splits[id(weight)] = (hidden_dim, hidden_dim)

    @classmethod
    def discover(cls, model: nn.Module) -> dict[int, tuple[int, ...]]:
        """Return ``{id(weight): row_splits}`` for all fused QKV and SwiGLU projections."""
        splits: dict[int, tuple[int, ...]] = {}
        for mod in model.modules():
            if not bool(getattr(mod, "use_fused_projections", False)):
                continue
            if hasattr(mod, "qkv_projection"):
                cls._record_qkv(mod, splits)
            if hasattr(mod, "gate_up"):
                cls._record_gate_up(mod, splits)
        return splits

    @staticmethod
    def validate(param: Tensor, splits: tuple[int, ...]) -> tuple[int, ...]:
        """Validate ``splits`` partitions ``param.size(0)`` into >= 2 positive slices."""
        if param.ndim < 2:
            raise ValueError(f"Expected >=2D parameter for split Muon, got {param.ndim}D.")
        if len(splits) < 2 or any(s <= 0 for s in splits):
            raise ValueError(f"Expected >=2 positive split sizes, got {splits}.")
        if sum(splits) != param.size(0):
            raise ValueError(
                f"Split sizes {splits} sum to {sum(splits)}, expected {param.size(0)}."
            )
        return splits
