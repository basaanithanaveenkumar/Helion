"""Pure-PyTorch blockwise 8-bit AdamW optimizer with optional Kahan summation."""

import math
from collections.abc import Iterable
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.optim import Optimizer


def _quantize_blockwise(tensor: Tensor, block_size: int) -> tuple[Tensor, Tensor]:
    """Quantize a tensor to symmetric int8 with fp32 per-block absmax scales."""
    # Step 1: flatten to fp32 and pad to a whole number of blocks.
    flat = tensor.detach().float().reshape(-1)  # (N,)
    numel = flat.numel()
    num_blocks = (numel + block_size - 1) // block_size
    pad_size = num_blocks * block_size - numel
    if pad_size > 0:
        flat = F.pad(flat, (0, pad_size))  # (num_blocks * block_size,)
    # Step 2: compute per-block absmax scales and inverse multipliers.
    blocks = flat.view(num_blocks, block_size)  # (num_blocks, block_size)
    scales = blocks.abs().amax(dim=1)  # (num_blocks,)
    zeros = torch.zeros_like(scales)  # (num_blocks,)
    inv_scales = torch.where(scales > 0.0, 127.0 / scales, zeros)  # (num_blocks,)
    # Step 3: scale, round, clamp to int8 range, and restore original shape.
    scaled = blocks * inv_scales.unsqueeze(1)  # (num_blocks, block_size)
    rounded = scaled.round()  # (num_blocks, block_size)
    clamped = rounded.clamp(-127.0, 127.0)  # (num_blocks, block_size)
    quant_flat = clamped.to(torch.int8).reshape(-1)  # (num_blocks * block_size,)
    quant = quant_flat[:numel].view_as(tensor).contiguous()  # same shape as tensor
    return quant, scales


def _dequantize_blockwise(quant: Tensor, scales: Tensor, block_size: int) -> Tensor:
    """Dequantize a symmetric int8 tensor using fp32 per-block absmax scales."""
    flat = quant.reshape(-1).float()  # (N,)
    numel = flat.numel()
    num_blocks = scales.numel()
    pad_size = num_blocks * block_size - numel
    if pad_size > 0:
        flat = F.pad(flat, (0, pad_size))  # (num_blocks * block_size,)
    blocks = flat.view(num_blocks, block_size)  # (num_blocks, block_size)
    unit_scales = (scales.float() / 127.0).unsqueeze(1)  # (num_blocks, 1)
    dequant = blocks * unit_scales  # (num_blocks, block_size)
    return dequant.reshape(-1)[:numel].view_as(quant)  # same shape as quant


def _quantize_v_uint8(tensor: Tensor, block_size: int) -> tuple[Tensor, Tensor]:
    """Quantize non-negative ``v`` via sqrt-compressed uint8 (2x levels, resists outlier g^2)."""
    # Step 1: take sqrt in fp32, flatten, and pad to block boundary.
    root_flat = tensor.detach().float().clamp_min(0.0).sqrt().reshape(-1)  # (N,)
    numel = root_flat.numel()
    num_blocks = (numel + block_size - 1) // block_size
    pad_size = num_blocks * block_size - numel
    if pad_size > 0:
        root_flat = F.pad(root_flat, (0, pad_size))  # (num_blocks * block_size,)
    # Step 2: compute per-block max scales and inverse multipliers.
    blocks = root_flat.view(num_blocks, block_size)  # (num_blocks, block_size)
    scales = blocks.amax(dim=1)  # (num_blocks,)
    zeros = torch.zeros_like(scales)  # (num_blocks,)
    inv_scales = torch.where(scales > 0.0, 255.0 / scales, zeros)  # (num_blocks,)
    # Step 3: scale, round, clamp to uint8 range, and restore original shape.
    scaled = blocks * inv_scales.unsqueeze(1)  # (num_blocks, block_size)
    rounded = scaled.round()  # (num_blocks, block_size)
    clamped = rounded.clamp(0.0, 255.0)  # (num_blocks, block_size)
    quant_flat = clamped.to(torch.uint8).reshape(-1)  # (num_blocks * block_size,)
    quant = quant_flat[:numel].view_as(tensor).contiguous()  # same shape as tensor
    return quant, scales


def _dequantize_v_uint8(quant: Tensor, scales: Tensor, block_size: int) -> Tensor:
    """Dequantize sqrt-compressed uint8 second moments back to non-negative fp32 ``v``."""
    flat = quant.reshape(-1).float()  # (N,)
    numel = flat.numel()
    num_blocks = scales.numel()
    pad_size = num_blocks * block_size - numel
    if pad_size > 0:
        flat = F.pad(flat, (0, pad_size))  # (num_blocks * block_size,)
    blocks = flat.view(num_blocks, block_size)  # (num_blocks, block_size)
    unit_scales = (scales.float() / 255.0).unsqueeze(1)  # (num_blocks, 1)
    root = blocks * unit_scales  # (num_blocks, block_size)
    squared = root * root  # (num_blocks, block_size)
    return squared.reshape(-1)[:numel].view_as(quant)  # same shape as quant


class AdamW8Bit(Optimizer):
    """AdamW using blockwise int8 moment states and optional Kahan summation for BF16."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        block_size: int = 256,
        use_kahan: bool = False,
    ) -> None:
        """Validate hyperparameters and initialize parameter groups."""
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr}.")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}.")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {weight_decay}.")
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}.")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"betas must be in [0, 1), got {betas}.")
        defaults: dict[str, Any] = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "block_size": block_size,
            "use_kahan": use_kahan,
        }
        super().__init__(params, defaults)

    def _init_state(self, param: Tensor, block_size: int, use_kahan: bool) -> dict[str, Any]:
        """Allocate quantized moment buffers and optional Kahan compensation buffer."""
        num_blocks = (param.numel() + block_size - 1) // block_size
        state: dict[str, Any] = {
            "step": 0,
            "m_q": torch.zeros(param.shape, dtype=torch.int8, device=param.device),
            "m_scale": torch.zeros(num_blocks, dtype=torch.float32, device=param.device),
            "v_q": torch.zeros(param.shape, dtype=torch.uint8, device=param.device),
            "v_scale": torch.zeros(num_blocks, dtype=torch.float32, device=param.device),
        }
        if use_kahan:
            state["comp"] = torch.zeros_like(param)
        return state

    def _apply_update(self, param: Tensor, state: dict[str, Any], delta: Tensor,
                      lr: float, weight_decay: float, use_kahan: bool) -> None:
        """Apply decoupled weight decay and parameter step, optionally via Kahan summation."""
        if use_kahan:
            comp = state["comp"]
            base = param.float()
            if weight_decay > 0.0:
                base = base * (1.0 - lr * weight_decay)
            target = base + comp.float() + delta
            rounded = target.to(param.dtype)
            comp.copy_((target - rounded.float()).to(comp.dtype))
            param.copy_(rounded)
            return
        if weight_decay > 0.0:
            param.mul_(1.0 - lr * weight_decay)
        param.add_(delta.to(param.dtype))

    def _step_param(self, param: Tensor, group: dict[str, Any]) -> None:
        """Update one parameter using quantized first and second moments."""
        grad = param.grad
        if grad is None:
            return
        block_size = group["block_size"]
        use_kahan = group["use_kahan"]
        state = self.state[param]
        if not state:
            state = self._init_state(param, block_size, use_kahan)
            self.state[param] = state
        state["step"] += 1
        step = state["step"]
        beta1, beta2 = group["betas"]
        # Step 1: dequantize first and second moments into fp32.
        grad_f = grad.detach().float()  # same shape as param
        exp_avg = _dequantize_blockwise(state["m_q"], state["m_scale"], block_size)
        exp_avg_sq = _dequantize_v_uint8(state["v_q"], state["v_scale"], block_size)
        # Step 2: update moments and re-quantize back to int8 / sqrt-uint8.
        exp_avg = beta1 * exp_avg + (1.0 - beta1) * grad_f
        grad_sq = grad_f * grad_f
        exp_avg_sq = beta2 * exp_avg_sq + (1.0 - beta2) * grad_sq
        state["m_q"], state["m_scale"] = _quantize_blockwise(exp_avg, block_size)
        state["v_q"], state["v_scale"] = _quantize_v_uint8(exp_avg_sq, block_size)
        # Step 3: apply bias correction and compute parameter delta.
        bias_correction1 = 1.0 - beta1**step
        bias_correction2 = math.sqrt(1.0 - beta2**step)
        step_size = group["lr"] / bias_correction1
        sqrt_v = exp_avg_sq.clamp_min(0.0).sqrt()
        denom = sqrt_v / bias_correction2 + group["eps"]
        delta = -step_size * (exp_avg / denom)
        self._apply_update(param, state, delta, group["lr"], group["weight_decay"], use_kahan)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load optimizer state while preserving int8 moments and un-truncated fp32 scales."""
        raw_scales: dict[int, dict[str, Tensor]] = {}
        for idx, entry in state_dict.get("state", {}).items():
            kept = {
                k: entry[k].detach().float().clone()
                for k in ("m_scale", "v_scale") if k in entry and isinstance(entry[k], Tensor)
            }
            if kept:
                raw_scales[idx] = kept
        super().load_state_dict(state_dict)
        # Restore exact fp32 scales because super().load_state_dict casts floats to param.dtype.
        param_ids = [p for group in self.param_groups for p in group["params"]]
        for idx, kept in raw_scales.items():
            if idx < len(param_ids) and param_ids[idx] in self.state:
                state = self.state[param_ids[idx]]
                for k, tensor in kept.items():
                    state[k] = tensor.to(device=param_ids[idx].device, dtype=torch.float32)
        for state in self.state.values():
            if "m_q" in state and state["m_q"].dtype != torch.int8:
                state["m_q"] = state["m_q"].to(torch.int8)
            if "v_q" in state and state["v_q"].dtype != torch.uint8:
                state["v_q"] = state["v_q"].to(torch.uint8)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        """Perform a single blockwise 8-bit AdamW optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for param in group["params"]:
                self._step_param(param, group)
        return loss
