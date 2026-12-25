"""Backward-pass gradient flow probe detecting broken computation graphs."""

from typing import Any

import torch.nn as nn

from helion.core.errors.gradient_flow_error import GradientFlowError


class GradientFlowProbe:
    """Inspects parameter gradients after ``loss.backward()`` for graph integrity."""

    def __init__(self, strict: bool = False, zero_tol: float = 0.0) -> None:
        """Configure strict raising on missing gradients and zero-grad tolerance."""
        if zero_tol < 0.0:
            raise ValueError(f"zero_tol must be >= 0, got {zero_tol}.")
        self.strict = strict
        self.zero_tol = zero_tol

    def _collect_stats(
        self, model: nn.Module
    ) -> tuple[dict[str, float], dict[str, float], list[str], list[str]]:
        """Gather gradient norms, abs means, missing-grad, and zero-grad names."""
        norms, means, missing, zeros = {}, {}, [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if param.grad is None:
                missing.append(name)
                norms[name], means[name] = 0.0, 0.0
                continue
            grad = param.grad.detach().float()
            norm_val = float(grad.norm(2).item())
            norms[name], means[name] = norm_val, float(grad.abs().mean().item())
            if norm_val <= self.zero_tol:
                zeros.append(name)
        return norms, means, missing, zeros

    def inspect(self, model: nn.Module) -> dict[str, Any]:
        """Return gradient health report; raise ``GradientFlowError`` if ``strict=True``.

        Unrouted sparse MoE experts (``*.routed_experts.*``) legitimately receive zero tokens
        on a given batch, so they are reported in ``unrouted_expert_params`` rather than
        failing the strict broken-graph check.
        """
        norms, means, missing, zeros = self._collect_stats(model)
        unrouted = [n for n in missing if ".routed_experts." in f".{n}"]
        broken = [n for n in missing if ".routed_experts." not in f".{n}"]
        if self.strict and broken:
            sample = ", ".join(broken[:5])
            raise GradientFlowError(
                f"Broken computation graph: {len(broken)} trainable parameter(s) have "
                f"grad=None (e.g. {sample})."
            )
        return {
            "param_norms": norms, "param_abs_means": means,
            "missing_grad_params": missing, "unrouted_expert_params": unrouted,
            "zero_grad_params": zeros, "is_healthy": len(broken) == 0,
        }
