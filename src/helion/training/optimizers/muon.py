"""Muon optimizer (Newton-Schulz orthogonalized momentum) with AdamW auxiliary group support."""

import math
from collections.abc import Iterable
from typing import Any

import torch
from torch import Tensor
from torch.optim import Optimizer

from helion.training.optimizers.fused_param_splits import FusedParamSplits


def _zeropower_via_newton_schulz(gradient: Tensor, steps: int = 5) -> Tensor:
    """Orthogonalize a 2D matrix update using the quintic Newton-Schulz iteration."""
    a, b, c = 3.4445, -4.7750, 2.0315
    work = gradient.bfloat16()  # (m, n)
    transposed = work.size(0) > work.size(1)
    if transposed:
        work = work.T  # (n, m) so Gram matrix is the smaller dimension
    work = work / (work.norm() + 1e-7)  # normalize spectral upper bound <= 1
    for _ in range(steps):
        gram = work @ work.T  # (r, r)
        poly = b * gram + c * (gram @ gram)  # (r, r) quintic polynomial term
        work = a * work + poly @ work  # (r, c) orthogonalization step
    if transposed:
        work = work.T  # (m, n)
    return work.to(dtype=gradient.dtype)  # (m, n)


class Muon(Optimizer):
    """Applies Muon updates to ``use_muon=True`` 2D+ groups and AdamW to remaining groups."""

    def __init__(
        self,
        params: Iterable[dict[str, Any]],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
        adamw_lr: float = 3e-4,
        adamw_betas: tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
        param_splits: dict[int, tuple[int, ...]] | None = None,
    ) -> None:
        """Validate hyperparameters and initialize parameter groups."""
        if lr <= 0.0 or adamw_lr <= 0.0:
            raise ValueError("Muon 'lr' and 'adamw_lr' must be > 0.")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}.")
        if ns_steps < 1:
            raise ValueError(f"ns_steps must be >= 1, got {ns_steps}.")
        defaults: dict[str, Any] = {
            "lr": lr, "momentum": momentum, "nesterov": nesterov, "ns_steps": ns_steps,
            "weight_decay": weight_decay, "use_muon": False,
            "adamw_lr": adamw_lr, "betas": adamw_betas, "eps": adamw_eps,
        }
        self._param_splits: dict[int, tuple[int, ...]] = dict(param_splits or {})
        super().__init__(params, defaults)

    def _muon_step(self, param: Tensor, group: dict[str, Any]) -> None:
        """Update one >=2D matrix parameter using Nesterov momentum + Newton-Schulz."""
        grad = param.grad
        if grad is None:
            return
        state = self.state[param]
        buf = state.get("momentum_buffer")
        if buf is None:
            buf = torch.zeros_like(grad)  # same shape as param
            state["momentum_buffer"] = buf
        buf.mul_(group["momentum"]).add_(grad)  # accumulate momentum
        update = grad.add(buf, alpha=group["momentum"]) if group["nesterov"] else buf
        flat = update.view(update.size(0), -1)  # (out, in)
        if (splits := self._param_splits.get(id(param))) is not None:
            valid = FusedParamSplits.validate(param, splits)
            in_dim = flat.size(1)
            if group["weight_decay"] > 0.0:
                param.mul_(1.0 - group["lr"] * group["weight_decay"])  # decoupled decay
            p_flat = param.view(param.size(0), -1)  # (sum(splits), in_dim)
            for s, chunk, p_slice in zip(
                valid, flat.split(valid, dim=0), p_flat.split(valid, dim=0), strict=True
            ):
                ortho = _zeropower_via_newton_schulz(chunk, steps=group["ns_steps"])  # (s, in_dim)
                scale_i = math.sqrt(max(1.0, float(s) / float(in_dim)))
                p_slice.add_(ortho, alpha=-group["lr"] * scale_i)  # match unfused rounding
            return
        ortho = _zeropower_via_newton_schulz(flat, steps=group["ns_steps"]).view_as(param)
        scale = math.sqrt(max(1.0, float(flat.size(0)) / float(flat.size(1))))
        if group["weight_decay"] > 0.0:
            param.mul_(1.0 - group["lr"] * group["weight_decay"])  # decoupled decay
        param.add_(ortho, alpha=-group["lr"] * scale)  # orthogonalized step

    def _adamw_step(self, param: Tensor, group: dict[str, Any]) -> None:
        """Update one non-Muon parameter (embedding, head, norm, or bias) with AdamW."""
        grad = param.grad
        if grad is None:
            return
        state = self.state[param]
        if not state:
            state["step"] = 0
            state["exp_avg"] = torch.zeros_like(param)
            state["exp_avg_sq"] = torch.zeros_like(param)
        state["step"] += 1
        step = state["step"]
        beta1, beta2 = group["betas"]
        lr = group.get("lr", group["adamw_lr"])
        if group["weight_decay"] > 0.0:
            param.mul_(1.0 - lr * group["weight_decay"])  # decoupled weight decay
        exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
        exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)  # first moment
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)  # second moment
        denom = (exp_avg_sq.sqrt() / math.sqrt(1.0 - beta2**step)).add_(group["eps"])
        step_size = lr / (1.0 - beta1**step)
        param.addcdiv_(exp_avg, denom, value=-step_size)  # bias-corrected step

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        """Perform a single Muon + AdamW optimization step."""
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            use_muon = bool(group.get("use_muon", False))
            for param in group["params"]:
                if use_muon and param.ndim >= 2:
                    self._muon_step(param, group)
                else:
                    self._adamw_step(param, group)
        return loss
