"""Selects leaf compute modules for ``torch.compile`` so checkpointed graphs never recompile."""

from __future__ import annotations

import torch
import torch.nn as nn
from loguru import logger

from helion.nn.layers.attention.grouped_query_attention import GroupedQueryAttention
from helion.nn.layers.attention.sliding_window_attention import SlidingWindowAttention
from helion.nn.layers.feedforward.swiglu import SwiGLU
from helion.nn.layers.looping.adaptive_delta_update import AdaptiveDeltaUpdate
from helion.nn.layers.looping.entry_modulation import EntryModulation
from helion.nn.layers.looping.loop_conditioned_sublayer import LoopConditionedSublayer
from helion.nn.layers.normalization.rms_norm import RMSNorm

# Compiling these leaves (instead of whole prelude/core/coda stages) keeps every compiled
# region outside torch.utils.checkpoint's dynamo-disabled frame, so per-layer checkpoint
# flags and layer types no longer force recompiles of GraphModule._call_mod.
_LEAF_TYPES: tuple[type[nn.Module], ...] = (
    GroupedQueryAttention,
    SlidingWindowAttention,
    SwiGLU,
    RMSNorm,
    AdaptiveDeltaUpdate,
    EntryModulation,
    LoopConditionedSublayer,
)
_MIN_RECOMPILE_LIMIT = 32


class CompileTargets:
    """Finds and compiles attention/SwiGLU/norm/ELR leaves in-place (no ``_orig_mod.`` keys)."""

    @staticmethod
    def find_leaves(model: nn.Module) -> list[tuple[str, nn.Module]]:
        """Return ``(fqn, module)`` for compute leaves, skipping nested descendants."""
        selected: list[tuple[str, nn.Module]] = []
        selected_prefixes: list[str] = []
        for fqn, mod in model.named_modules():
            if not isinstance(mod, _LEAF_TYPES):
                continue
            if any(fqn.startswith(p) for p in selected_prefixes):
                continue
            selected.append((fqn, mod))
            if fqn:
                selected_prefixes.append(f"{fqn}.")
        return selected

    @staticmethod
    def compile_leaves(model: nn.Module) -> int:
        """Compile each leaf in-place; return how many were compiled (0 means none found)."""
        leaves = CompileTargets.find_leaves(model)
        if not leaves:
            return 0
        # Leaves of one class share a code object; window size / train-eval adds a few variants.
        cfg = torch._dynamo.config
        cfg.recompile_limit = max(int(cfg.recompile_limit), _MIN_RECOMPILE_LIMIT)
        for fqn, mod in leaves:
            if isinstance(mod, LoopConditionedSublayer):
                mod.compile_modulation()
            elif ".routed_experts." in f".{fqn}.":
                mod.compile(dynamic=True)
            else:
                mod.compile()
        counts: dict[str, int] = {}
        for _, mod in leaves:
            counts[type(mod).__name__] = counts.get(type(mod).__name__, 0) + 1
        logger.info("Compiled {} leaf modules with torch.compile: {}", len(leaves), counts)
        return len(leaves)
