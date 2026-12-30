"""Compiled component-wise Newton-Schulz kernels for fused QKV and SwiGLU weights."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
from loguru import logger
from torch import Tensor

from helion.training.optimizers.adamw_8bit import (
    _dequantize_blockwise,
    _quantize_blockwise,
)
from helion.training.optimizers.muon_8bit_kernels import _newton_schulz_static


class Muon8BitSplitKernels:
    """Pure-tensor split-orthogonalized Muon 8-bit kernels with lazy CUDA compilation.

    Bit-exact momentum quantization parity with unfused projections holds whenever
    ``in_dim % block_size == 0`` (e.g. Helion 7B ``in_dim = 3072 = 12 * 256``).
    """

    _compiled: dict[tuple[Any, ...], Callable[..., Any]] = {}
    _warmed: set[tuple[Any, ...]] = set()
    _failed: set[tuple[Any, ...]] = set()

    @staticmethod
    def split_scalars(
        group: dict[str, Any], splits: tuple[int, ...], in_dim: int, device: torch.device
    ) -> Tensor:
        """Pack ``[momentum, lr, wd_factor, scale_0, ...]`` into a 1D fp32 device tensor."""
        lr = float(group["lr"])
        wd_factor = 1.0 - lr * float(group["weight_decay"])
        scales = [math.sqrt(max(1.0, float(s) / float(in_dim))) for s in splits]
        vals = [float(group["momentum"]), lr, wd_factor, *scales]
        return torch.tensor(vals, dtype=torch.float32, device=device)

    @staticmethod
    def split_step_fn(
        param: Tensor, grad: Tensor, buf_q: Tensor, buf_scale: Tensor, scalars: Tensor,
        block_size: int, nesterov: bool, ns_steps: int,
        splits: tuple[int, ...], transposed_flags: tuple[bool, ...],
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Update int8 momentum and orthogonalize each fused row-slice independently."""
        momentum, lr = scalars[0], scalars[1]
        grad_f = grad.detach().float()  # (out_dim, in_dim)
        buf = _dequantize_blockwise(buf_q, buf_scale, block_size)  # (out_dim, in_dim)
        buf = momentum * buf + grad_f  # (out_dim, in_dim)
        new_q, new_s = _quantize_blockwise(buf, block_size)
        update = grad_f + momentum * buf if nesterov else buf  # (out_dim, in_dim)
        flat = update.view(param.size(0), -1)  # (sum(splits), in_dim)
        scaled_orthos: list[Tensor] = []
        for idx, (chunk, tr) in enumerate(
            zip(flat.split(splits, dim=0), transposed_flags, strict=True)
        ):
            ortho = _newton_schulz_static(chunk, ns_steps, tr)  # (s_i, in_dim)
            scaled_orthos.append(scalars[3 + idx] * ortho)  # (s_i, in_dim)
        delta = (-lr) * torch.cat(scaled_orthos, dim=0).view_as(param)  # (out_dim, in_dim)
        return new_q, new_s, delta

    @staticmethod
    def split_apply_fn(
        param: Tensor, grad: Tensor, buf_q: Tensor, buf_scale: Tensor, scalars: Tensor,
        block_size: int, nesterov: bool, ns_steps: int,
        splits: tuple[int, ...], transposed_flags: tuple[bool, ...],
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute updated parameter (with weight decay) and int8 momentum buffer."""
        new_q, new_s, delta = Muon8BitSplitKernels.split_step_fn(
            param, grad, buf_q, buf_scale, scalars, block_size,
            nesterov, ns_steps, splits, transposed_flags,
        )
        new_param = (param.float() * scalars[2] + delta).to(param.dtype)  # (out_dim, in_dim)
        return new_param, new_q, new_s

    @classmethod
    def _dispatch(
        cls, key: tuple[Any, ...], fn: Callable[..., Any], is_cuda: bool, use_compile: bool,
        *args: Any,
    ) -> Any:
        """Run ``fn`` compiled on CUDA with per-key fallback across lazy compilation."""
        if not (is_cuda and use_compile and key not in cls._failed):
            return fn(*args)
        compiled = cls._compiled.get(key)
        if compiled is not None and key in cls._warmed:
            return compiled(*args)
        try:
            if compiled is None:
                compiled = torch.compile(fn, dynamic=True)
                cls._compiled[key] = compiled
            result = compiled(*args)
            cls._warmed.add(key)
            return result
        except Exception as exc:
            cls._compiled.pop(key, None)
            cls._failed.add(key)
            logger.warning(
                "Muon8BitSplitKernels failed to compile '{}': {}; falling back to eager.",
                key, exc,
            )
            return fn(*args)

    @classmethod
    def run_split_step(
        cls, use_compile: bool, param: Tensor, grad: Tensor, buf_q: Tensor, buf_scale: Tensor,
        scalars: Tensor, block_size: int, nesterov: bool, ns_steps: int,
        splits: tuple[int, ...], transposed_flags: tuple[bool, ...],
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Execute ``split_step_fn`` (compiled on CUDA when ``use_compile`` is True)."""
        key = ("split_step", splits, transposed_flags, block_size, nesterov, ns_steps)
        return cls._dispatch(
            key, cls.split_step_fn, param.is_cuda, use_compile, param, grad, buf_q, buf_scale,
            scalars, block_size, nesterov, ns_steps, splits, transposed_flags,
        )

    @classmethod
    def run_split_apply(
        cls, use_compile: bool, param: Tensor, grad: Tensor, buf_q: Tensor, buf_scale: Tensor,
        scalars: Tensor, block_size: int, nesterov: bool, ns_steps: int,
        splits: tuple[int, ...], transposed_flags: tuple[bool, ...],
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Execute ``split_apply_fn`` (compiled on CUDA when ``use_compile`` is True)."""
        key = ("split_apply", splits, transposed_flags, block_size, nesterov, ns_steps)
        return cls._dispatch(
            key, cls.split_apply_fn, param.is_cuda, use_compile, param, grad, buf_q, buf_scale,
            scalars, block_size, nesterov, ns_steps, splits, transposed_flags,
        )

    @classmethod
    def execute(
        cls, use_compile: bool, param: Tensor, grad: Tensor, state: dict[str, Any],
        scalars: Tensor, group: dict[str, Any], splits: tuple[int, ...], in_dim: int,
        apply_kahan: Callable[[Tensor, dict[str, Any], Tensor, float, float, bool], None],
    ) -> None:
        """Update one fused Muon parameter in-place using split Newton-Schulz orthogonalization."""
        block_size, use_kahan = int(group["block_size"]), bool(group["use_kahan"])
        nesterov, ns_steps = bool(group["nesterov"]), int(group["ns_steps"])
        tr_flags = tuple(s > in_dim for s in splits)
        if use_kahan:
            state["buf_q"], state["buf_scale"], delta = cls.run_split_step(
                use_compile, param, grad, state["buf_q"], state["buf_scale"], scalars,
                block_size, nesterov, ns_steps, splits, tr_flags,
            )
            apply_kahan(param, state, delta, group["lr"], group["weight_decay"], True)
            return
        new_p, state["buf_q"], state["buf_scale"] = cls.run_split_apply(
            use_compile, param, grad, state["buf_q"], state["buf_scale"], scalars,
            block_size, nesterov, ns_steps, splits, tr_flags,
        )
        param.copy_(new_p)
