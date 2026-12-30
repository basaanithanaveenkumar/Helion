"""Fused Triton ``silu(g) * u`` activation kernel with exact PyTorch fallback."""

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    # Keep Triton JIT signatures unannotated except tl.constexpr (JIT resolves annotations).
    @triton.jit
    def _silu_mul_fwd_kernel(  # type: ignore[no-untyped-def]
        gate_up_ptr,
        out_ptr,
        n_rows,
        hidden,
        stride_in_row,
        stride_out_row,
        BLOCK: tl.constexpr,
    ):
        """Compute ``silu(g) * u`` in float32 for one row slice of ``gate_up``."""
        row = tl.program_id(0)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = (row < n_rows) & (col < hidden)
        in_base = row * stride_in_row
        g = tl.load(gate_up_ptr + in_base + col, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gate_up_ptr + in_base + hidden + col, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        y = (g * sig) * u
        tl.store(out_ptr + row * stride_out_row + col, y, mask=mask)

    @triton.jit
    def _silu_mul_bwd_kernel(  # type: ignore[no-untyped-def]
        grad_out_ptr,
        gate_up_ptr,
        grad_in_ptr,
        n_rows,
        hidden,
        stride_dy_row,
        stride_in_row,
        stride_dx_row,
        BLOCK: tl.constexpr,
    ):
        """Compute exact ``(dL/dg, dL/du)`` in float32 for ``y = silu(g) * u``."""
        row = tl.program_id(0)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = (row < n_rows) & (col < hidden)
        in_base = row * stride_in_row
        dx_base = row * stride_dx_row
        dy = tl.load(grad_out_ptr + row * stride_dy_row + col, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_up_ptr + in_base + col, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gate_up_ptr + in_base + hidden + col, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu_g = g * sig
        # d/dg [g * sigmoid(g)] = sigmoid(g) * (1 + g * (1 - sigmoid(g)))
        d_silu = sig * (1.0 + g * (1.0 - sig))
        dg = dy * u * d_silu
        du = dy * silu_g
        tl.store(grad_in_ptr + dx_base + col, dg, mask=mask)
        tl.store(grad_in_ptr + dx_base + hidden + col, du, mask=mask)


def _silu_mul_eager(gate_up: Tensor) -> Tensor:
    """Exact PyTorch fallback matching ``F.silu(g) * u`` (also safe under torch.compile)."""
    g, u = gate_up.chunk(2, dim=-1)  # (..., H), (..., H)
    return F.silu(g) * u  # (..., H)


def _should_use_triton(gate_up: Tensor) -> bool:
    """Return True when the CUDA Triton kernel can run without causing compile graph breaks."""
    return bool(
        _HAS_TRITON
        and gate_up.is_cuda
        and not torch.compiler.is_compiling()
        and gate_up.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )


class FusedSiLUMul(torch.autograd.Function):
    """Autograd wrapper fusing ``silu(gate) * up`` forward and backward in float32."""

    @staticmethod
    def forward(ctx: Any, gate_up: Tensor) -> Tensor:
        """Compute ``silu(g) * u`` from concatenated ``gate_up`` of shape ``(..., 2*H)``."""
        x = gate_up.contiguous()
        orig_shape = x.shape[:-1]
        two_h = x.shape[-1]
        if two_h % 2 != 0:
            raise ValueError(f"Expected even last dim for gate_up, got {two_h}.")
        hidden = two_h // 2
        x_2d = x.view(-1, two_h)  # (N, 2*H)
        n_rows = x_2d.shape[0]
        out_2d = torch.empty((n_rows, hidden), device=x.device, dtype=x.dtype)  # (N, H)
        if n_rows > 0:
            block = 1024
            grid = (n_rows, triton.cdiv(hidden, block))
            _silu_mul_fwd_kernel[grid](
                x_2d, out_2d, n_rows, hidden, x_2d.stride(0), out_2d.stride(0), BLOCK=block
            )
        ctx.save_for_backward(x_2d)
        ctx.hidden = hidden
        return out_2d.view(*orig_shape, hidden)  # (..., H)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> Tensor:
        """Compute exact gradient ``(dL/dg, dL/du)`` concatenated to ``(..., 2*H)``."""
        (x_2d,) = ctx.saved_tensors
        hidden: int = ctx.hidden
        dy_2d = grad_out.contiguous().view(-1, hidden)  # (N, H)
        n_rows = x_2d.shape[0]
        dx_2d = torch.empty_like(x_2d)  # (N, 2*H)
        if n_rows > 0:
            block = 1024
            grid = (n_rows, triton.cdiv(hidden, block))
            _silu_mul_bwd_kernel[grid](
                dy_2d,
                x_2d,
                dx_2d,
                n_rows,
                hidden,
                dy_2d.stride(0),
                x_2d.stride(0),
                dx_2d.stride(0),
                BLOCK=block,
            )
        return dx_2d.view(*grad_out.shape[:-1], 2 * hidden)  # (..., 2*H)


def fused_silu_mul(gate_up: Tensor) -> Tensor:
    """Apply fused ``silu(g) * u`` on CUDA eager or exact PyTorch on CPU/torch.compile."""
    if gate_up.shape[-1] % 2 != 0:
        raise ValueError(f"Expected even last dim for gate_up, got {gate_up.shape[-1]}.")
    if _should_use_triton(gate_up):
        out: Tensor = FusedSiLUMul.apply(gate_up)
        return out
    return _silu_mul_eager(gate_up)
