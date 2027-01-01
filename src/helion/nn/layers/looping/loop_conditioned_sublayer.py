"""ELR loop-conditioned wrapper for a single bare sublayer."""

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from helion.core.registry import LAYERS


def _pre_modulate_functional(
    normed: Tensor,
    cond: Tensor,
    w_scale: Tensor,
    w_shift: Tensor,
    w_gate: Tensor,
    w_down: Tensor,
    w_up: Tensor,
) -> Tensor:
    """Shared functional AdaLN + gated low-rank adapter so all instances reuse 1 graph."""
    h = (1.0 + F.linear(cond, w_scale)) * normed + F.linear(cond, w_shift)  # (B, T, D)
    return h + F.linear(F.linear(cond, w_gate) * F.linear(h, w_down), w_up)  # (B, T, D)


def _post_modulate_functional(
    tokens: Tensor,
    op_out: Tensor,
    cond: Tensor,
    w_out: Tensor,
) -> Tensor:
    """Shared functional conditioned residual so all instances reuse 1 graph."""
    return tokens + (1.0 + F.linear(cond, w_out)) * op_out  # (B, T, D)


_COMPILED_PRE: Any = None
_COMPILED_POST: Any = None


def _get_compiled_modulators() -> tuple[Any, Any]:
    """Lazily compile the shared pre/post modulation functions once per process."""
    global _COMPILED_PRE, _COMPILED_POST
    if _COMPILED_PRE is None:
        _COMPILED_PRE = torch.compile(_pre_modulate_functional)
        _COMPILED_POST = torch.compile(_post_modulate_functional)
    return _COMPILED_PRE, _COMPILED_POST


@LAYERS.register("loop_conditioned_sublayer")
class LoopConditionedSublayer(nn.Module):
    """Applies AdaLN modulation, gated low-rank adapter, and conditioned residual to bare ``fn``."""

    model_dim: int
    d_cond: int
    rank: int

    def __init__(self, model_dim: int, d_cond: int = 256, rank: int = 256) -> None:
        """Initialize zero-init conditioning projections and normal-init low-rank factors."""
        super().__init__()
        if model_dim <= 0:
            raise ValueError(f"model_dim must be positive, got {model_dim}.")
        if d_cond <= 0:
            raise ValueError(f"d_cond must be positive, got {d_cond}.")
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}.")
        self.model_dim = model_dim
        self.d_cond = d_cond
        self.rank = rank
        self.scale = nn.Linear(d_cond, model_dim, bias=False)  # lambda
        self.shift = nn.Linear(d_cond, model_dim, bias=False)  # mu
        self.out = nn.Linear(d_cond, model_dim, bias=False)  # omega
        self.gate = nn.Linear(d_cond, rank, bias=False)  # g
        self.down = nn.Linear(model_dim, rank, bias=False)  # B
        self.up = nn.Linear(rank, model_dim, bias=False)  # A
        # Zero-init conditioning heads so step 0 matches an unconditioned pre-norm residual.
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.shift.weight)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.gate.weight)
        # Normal-init low-rank matrices so the gated adapter receives immediate gradients.
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.normal_(self.up.weight, std=0.02)
        self._pre_fn: Callable[[Tensor, Tensor], Tensor] = self._pre_modulate
        self._post_fn: Callable[[Tensor, Tensor, Tensor], Tensor] = self._post_modulate

    def _pre_modulate(self, normed: Tensor, cond: Tensor) -> Tensor:
        """Apply AdaLN scale/shift and gated low-rank adapter to normalized tokens."""
        h = (1.0 + self.scale(cond)) * normed + self.shift(cond)  # (B, T, D)
        return h + self.up(self.gate(cond) * self.down(h))  # (B, T, D)

    def _post_modulate(self, tokens: Tensor, op_out: Tensor, cond: Tensor) -> Tensor:
        """Scale sublayer output by conditioning head and add residual."""
        return tokens + (1.0 + self.out(cond)) * op_out  # (B, T, D)

    def compile_modulation(self) -> None:
        """Compile pure-tensor pre/post modulation in-place without tracing ``norm``/``fn``."""
        linears = (self.scale, self.shift, self.out, self.gate, self.down, self.up)
        if all(type(mod) is nn.Linear and mod.bias is None for mod in linears):
            pre_c, post_c = _get_compiled_modulators()

            def _pre(normed: Tensor, cond: Tensor) -> Tensor:
                return pre_c(
                    normed, cond, self.scale.weight, self.shift.weight,
                    self.gate.weight, self.down.weight, self.up.weight,
                )

            def _post(tokens: Tensor, op_out: Tensor, cond: Tensor) -> Tensor:
                return post_c(tokens, op_out, cond, self.out.weight)

            self._pre_fn = _pre
            self._post_fn = _post
            return
        pre_compiled: Any = torch.compile(self._pre_modulate)
        post_compiled: Any = torch.compile(self._post_modulate)
        self._pre_fn = pre_compiled
        self._post_fn = post_compiled

    def forward(
        self,
        tokens: Tensor,
        cond: Tensor,
        norm: nn.Module,
        fn: Callable[[Tensor], Tensor],
    ) -> Tensor:
        """Normalize, modulate, adapt, run bare ``fn``, and apply conditioned residual."""
        normed = norm(tokens)  # (B, T, D)
        h = self._pre_fn(normed, cond)  # (B, T, D)
        return self._post_fn(tokens, fn(h), cond)  # (B, T, D)
