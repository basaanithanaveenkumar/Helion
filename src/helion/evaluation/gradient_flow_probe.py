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

    def inspect(self, model: nn.Module) -> dict[str, Any]:
        """Return ``{"param_norms", "param_abs_means", "missing_grad_params",
        "zero_grad_params", "is_healthy"}``.

        Raises ``GradientFlowError`` when ``strict=True`` and ``missing_grad_params``
        is non-empty.
        """
        param_norms: dict[str, float] = {}
        param_abs_means: dict[str, float] = {}
        missing: list[str] = []
        zeros: list[str] = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if param.grad is None:
                missing.append(name)
                param_norms[name] = 0.0
                param_abs_means[name] = 0.0
                continue
            grad = param.grad.detach().float()
            norm_val = float(grad.norm(2).item())
            abs_mean = float(grad.abs().mean().item())
            param_norms[name] = norm_val
            param_abs_means[name] = abs_mean
            if norm_val <= self.zero_tol:
                zeros.append(name)
        is_healthy = len(missing) == 0
        if self.strict and missing:
            sample = ", ".join(missing[:5])
            raise GradientFlowError(
                f"Broken computation graph: {len(missing)} trainable parameter(s) have "
                f"grad=None (e.g. {sample})."
            )
        return {
            "param_norms": param_norms,
            "param_abs_means": param_abs_means,
            "missing_grad_params": missing,
            "zero_grad_params": zeros,
            "is_healthy": is_healthy,
        }
