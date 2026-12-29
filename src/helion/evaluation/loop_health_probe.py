"""Backward-pass health probe for looped models detecting blow-ups and dead gradients."""

import math
from typing import Any

import torch
import torch.nn as nn

_HEAD_TOKENS: tuple[str, ...] = (
    "attn_cond.scale",
    "attn_cond.shift",
    "attn_cond.out",
    "attn_cond.gate",
    "ffn_cond.scale",
    "ffn_cond.shift",
    "ffn_cond.out",
    "ffn_cond.gate",
    "exit_gate",
    "reinject",
    "entry_modulation.scale",
    "entry_modulation.shift",
    "w_beta",
    "gamma",
)
_ADAPTER_TOKENS: tuple[str, ...] = (
    "attn_cond.down",
    "attn_cond.up",
    "ffn_cond.down",
    "ffn_cond.up",
)


def _matches_any(param_name: str, tokens: tuple[str, ...]) -> bool:
    """Return True if any dot-bounded token appears inside ``param_name``."""
    padded = f".{param_name}."
    return any(f".{token}." in padded for token in tokens)


def _max_diagnostic(diagnostics: dict[str, Any] | None, key: str) -> float:
    """Return the maximum numeric value under ``key``, or ``0.0`` if absent."""
    if not diagnostics:
        return 0.0
    values = diagnostics.get(key)
    if not values:
        return 0.0
    floats = [
        float(v.detach().item()) if isinstance(v, torch.Tensor) else float(v)
        for v in values
    ]
    if any(math.isnan(x) for x in floats):
        return float("nan")
    return max(floats)


class LoopHealthProbe:
    """Inspects looped model gradients and loop diagnostics after ``loss.backward()``."""

    def __init__(self, max_act_rms: float = 50.0) -> None:
        """Configure the activation RMS threshold used to flag blow-ups."""
        if max_act_rms <= 0.0:
            raise ValueError(f"max_act_rms must be > 0, got {max_act_rms}.")
        self.max_act_rms = max_act_rms

    def _accumulate_grad_stats(self, model: nn.Module) -> tuple[int, float, float]:
        """Count dead head/adapter grads and compute L2 norms for heads and adapters."""
        dead_count = 0
        head_sq_sum = 0.0
        adapter_sq_sum = 0.0
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            is_head = _matches_any(name, _HEAD_TOKENS)
            is_adapter = _matches_any(name, _ADAPTER_TOKENS)
            if not (is_head or is_adapter):
                continue
            if param.grad is None:
                dead_count += 1
                continue
            grad = param.grad.detach().float()
            if float(grad.abs().sum().item()) == 0.0:
                dead_count += 1
            sq_norm = float(grad.pow(2).sum().item())
            if is_head:
                head_sq_sum += sq_norm
            if is_adapter:
                adapter_sq_sum += sq_norm
        return dead_count, math.sqrt(head_sq_sum), math.sqrt(adapter_sq_sum)

    def inspect(
        self, model: nn.Module, diagnostics: dict[str, Any] | None = None
    ) -> dict[str, float]:
        """Return flat loop health metrics after a backward pass."""
        dead_count, head_norm, adapter_norm = self._accumulate_grad_stats(model)
        act_rms_max = _max_diagnostic(diagnostics, "loop_act_rms")
        state_delta_max = _max_diagnostic(diagnostics, "loop_state_delta_norm")
        is_blowing_up = (not math.isfinite(act_rms_max)) or (act_rms_max > self.max_act_rms)
        return {
            "loop/dead_grad_count": float(dead_count),
            "loop/head_grad_norm": head_norm,
            "loop/adapter_grad_norm": adapter_norm,
            "loop/act_rms_max": act_rms_max,
            "loop/state_delta_norm_max": state_delta_max,
            "loop/is_blowing_up": 1.0 if is_blowing_up else 0.0,
        }
