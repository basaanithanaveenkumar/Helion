"""Compiled tensor-scalar step kernels for ``Muon8Bit`` (eager fallback on CPU)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from loguru import logger
from torch import Tensor

from helion.training.optimizers.adamw_8bit import (
    _dequantize_blockwise,
    _dequantize_v_uint8,
    _quantize_blockwise,
    _quantize_v_uint8,
)

_NS_A, _NS_B, _NS_C = 3.4445, -4.7750, 2.0315


def _newton_schulz_static(gradient: Tensor, steps: int, transposed: bool) -> Tensor:
    """Quintic Newton-Schulz orthogonalization with a static ``transposed`` flag."""
    work = gradient.bfloat16()  # (m, n)
    if transposed:
        work = work.T  # (n, m) so Gram matrix is smaller
    work = work / (work.norm() + 1e-7)  # normalize spectral upper bound <= 1
    for _ in range(steps):
        gram = work @ work.T  # (r, r)
        poly = _NS_B * gram + _NS_C * (gram @ gram)  # (r, r)
        work = _NS_A * work + poly @ work  # (r, c)
    if transposed:
        work = work.T  # (m, n)
    return work.float()  # (m, n)


class Muon8BitKernels:
    """Pure-tensor Muon/AdamW 8-bit kernels lazily compiled with ``torch.compile`` on CUDA."""

    _compiled: dict[str, Callable[..., Any]] = {}
    _warmed: set[str] = set()
    _failed: set[str] = set()

    @staticmethod
    def muon_scalars(group: dict[str, Any], scale: float, device: torch.device) -> Tensor:
        """Pack Muon hyperparameters into a 1D fp32 device tensor to avoid recompiles."""
        lr = float(group["lr"])
        wd = 1.0 - lr * float(group["weight_decay"])
        return torch.tensor([float(group["momentum"]), lr, wd, scale], dtype=torch.float32, device=device)  # noqa: E501

    @staticmethod
    def adamw_scalars(group: dict[str, Any], step: int, device: torch.device) -> Tensor:
        """Pack AdamW hyperparameters into a 1D fp32 device tensor to avoid recompiles."""
        b1, b2 = group["betas"]
        lr = float(group.get("lr", group["adamw_lr"]))
        wd = 1.0 - lr * float(group["weight_decay"])
        vals = [float(b1), float(b2), float(group["eps"]), lr / (1.0 - b1**step), (1.0 - b2**step) ** -0.5, wd]  # noqa: E501
        return torch.tensor(vals, dtype=torch.float32, device=device)

    @staticmethod
    def muon_step_fn(
        param: Tensor, grad: Tensor, buf_q: Tensor, buf_scale: Tensor,
        scalars: Tensor, block_size: int, nesterov: bool, ns_steps: int, transposed: bool,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute updated int8 momentum and fp32 ``delta`` for one Muon parameter."""
        momentum, lr, scale = scalars[0], scalars[1], scalars[3]
        grad_f = grad.detach().float()
        buf = momentum * _dequantize_blockwise(buf_q, buf_scale, block_size) + grad_f
        new_q, new_s = _quantize_blockwise(buf, block_size)
        update = (grad_f + momentum * buf if nesterov else buf).view(grad_f.size(0), -1)
        ortho = _newton_schulz_static(update, ns_steps, transposed).view_as(param)
        return new_q, new_s, (-lr * scale) * ortho

    @staticmethod
    def muon_apply_fn(
        param: Tensor, grad: Tensor, buf_q: Tensor, buf_scale: Tensor,
        scalars: Tensor, block_size: int, nesterov: bool, ns_steps: int, transposed: bool,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute updated parameter (with weight decay) and int8 momentum buffer."""
        new_q, new_s, delta = Muon8BitKernels.muon_step_fn(
            param, grad, buf_q, buf_scale, scalars, block_size, nesterov, ns_steps, transposed
        )
        return (param.float() * scalars[2] + delta).to(param.dtype), new_q, new_s

    @staticmethod
    def muon_apply_inplace_fn(
        param: Tensor, grad: Tensor, buf_q: Tensor, buf_scale: Tensor,
        scalars: Tensor, block_size: int, nesterov: bool, ns_steps: int, transposed: bool,
    ) -> None:
        """Update ``param`` and quantized momentum in-place so Inductor fuses writes."""
        new_p, new_q, new_s = Muon8BitKernels.muon_apply_fn(
            param, grad, buf_q, buf_scale, scalars, block_size, nesterov, ns_steps, transposed
        )
        param.copy_(new_p)
        buf_q.copy_(new_q)
        buf_scale.copy_(new_s)

    @staticmethod
    def adamw_step_fn(
        grad: Tensor, m_q: Tensor, m_scale: Tensor, v_q: Tensor, v_scale: Tensor,
        scalars: Tensor, block_size: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Compute updated int8/uint8 AdamW moments and fp32 ``delta``."""
        beta1, beta2, eps, step_size, inv_bc2_sqrt = (
            scalars[0], scalars[1], scalars[2], scalars[3], scalars[4],
        )
        grad_f = grad.detach().float()
        exp_avg = beta1 * _dequantize_blockwise(m_q, m_scale, block_size) + (1.0 - beta1) * grad_f
        exp_avg_sq = (
            beta2 * _dequantize_v_uint8(v_q, v_scale, block_size) + (1.0 - beta2) * (grad_f * grad_f)  # noqa: E501
        )
        new_m_q, new_m_s = _quantize_blockwise(exp_avg, block_size)
        new_v_q, new_v_s = _quantize_v_uint8(exp_avg_sq, block_size)
        denom = exp_avg_sq.clamp_min(0.0).sqrt() * inv_bc2_sqrt + eps
        return new_m_q, new_m_s, new_v_q, new_v_s, -step_size * (exp_avg / denom)

    @staticmethod
    def adamw_apply_fn(
        param: Tensor, grad: Tensor, m_q: Tensor, m_scale: Tensor, v_q: Tensor, v_scale: Tensor,
        scalars: Tensor, block_size: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Compute updated parameter (with weight decay) and int8/uint8 AdamW moments."""
        new_m_q, new_m_s, new_v_q, new_v_s, delta = Muon8BitKernels.adamw_step_fn(
            grad, m_q, m_scale, v_q, v_scale, scalars, block_size
        )
        new_param = (param.float() * scalars[5] + delta).to(param.dtype)
        return new_param, new_m_q, new_m_s, new_v_q, new_v_s

    @staticmethod
    def adamw_apply_inplace_fn(
        param: Tensor, grad: Tensor, m_q: Tensor, m_scale: Tensor, v_q: Tensor, v_scale: Tensor,
        scalars: Tensor, block_size: int,
    ) -> None:
        """Update ``param`` and quantized AdamW moments in-place so Inductor fuses writes."""
        new_p, new_m_q, new_m_s, new_v_q, new_v_s = Muon8BitKernels.adamw_apply_fn(
            param, grad, m_q, m_scale, v_q, v_scale, scalars, block_size
        )
        param.copy_(new_p)
        m_q.copy_(new_m_q)
        m_scale.copy_(new_m_s)
        v_q.copy_(new_v_q)
        v_scale.copy_(new_v_s)

    @classmethod
    def _dispatch(
        cls, name: str, fn: Callable[..., Any], is_cuda: bool, use_compile: bool, *args: Any
    ) -> Any:
        """Run ``fn`` compiled on CUDA with per-kernel fallback across lazy compilation."""
        if not (is_cuda and use_compile and name not in cls._failed):
            return fn(*args)
        compiled = cls._compiled.get(name)
        if compiled is not None and name in cls._warmed:
            return compiled(*args)
        try:
            if compiled is None:
                compiled = torch.compile(fn, dynamic=True)
                cls._compiled[name] = compiled
            result = compiled(*args)
            cls._warmed.add(name)
            return result
        except Exception as exc:
            cls._compiled.pop(name, None)
            cls._failed.add(name)
            logger.warning(
                "Muon8BitKernels failed to compile '{}': {}; falling back to eager.", name, exc
            )
            return fn(*args)

    @classmethod
    def run_muon_step(cls, use_compile: bool, *args: Any) -> tuple[Tensor, Tensor, Tensor]:
        """Execute ``muon_step_fn`` (compiled on CUDA when ``use_compile`` is True)."""
        return cls._dispatch("muon_step", cls.muon_step_fn, args[0].is_cuda, use_compile, *args)

    @classmethod
    def run_muon_apply(cls, use_compile: bool, *args: Any) -> tuple[Tensor, Tensor, Tensor]:
        """Execute ``muon_apply_fn`` (compiled on CUDA when ``use_compile`` is True)."""
        return cls._dispatch("muon_apply", cls.muon_apply_fn, args[0].is_cuda, use_compile, *args)

    @classmethod
    def run_muon_apply_inplace(cls, use_compile: bool, *args: Any) -> None:
        """Execute ``muon_apply_inplace_fn`` (compiled on CUDA when ``use_compile`` is True)."""
        cls._dispatch("muon_apply_ip", cls.muon_apply_inplace_fn, args[0].is_cuda, use_compile, *args)  # noqa: E501

    @classmethod
    def run_adamw_step(cls, use_compile: bool, *args: Any) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:  # noqa: E501
        """Execute ``adamw_step_fn`` (compiled on CUDA when ``use_compile`` is True)."""
        return cls._dispatch("adamw_step", cls.adamw_step_fn, args[0].is_cuda, use_compile, *args)

    @classmethod
    def run_adamw_apply(cls, use_compile: bool, *args: Any) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:  # noqa: E501
        """Execute ``adamw_apply_fn`` (compiled on CUDA when ``use_compile`` is True)."""
        return cls._dispatch("adamw_apply", cls.adamw_apply_fn, args[0].is_cuda, use_compile, *args)

    @classmethod
    def run_adamw_apply_inplace(cls, use_compile: bool, *args: Any) -> None:
        """Execute ``adamw_apply_inplace_fn`` (compiled on CUDA when ``use_compile`` is True)."""
        cls._dispatch("adamw_apply_ip", cls.adamw_apply_inplace_fn, args[0].is_cuda, use_compile, *args)  # noqa: E501
