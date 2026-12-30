"""Pure-PyTorch blockwise 8-bit Muon optimizer with 8-bit AdamW auxiliary groups."""

import math
from collections.abc import Iterable
from typing import Any

import torch
from torch import Tensor
from torch.optim import Optimizer

from helion.training.optimizers.fused_param_splits import FusedParamSplits
from helion.training.optimizers.muon_8bit_kernels import Muon8BitKernels
from helion.training.optimizers.muon_8bit_split_kernels import Muon8BitSplitKernels


class Muon8Bit(Optimizer):
    """Muon with int8 quantized momentum and int8 AdamW moments for non-Muon parameters."""

    def __init__(
        self, params: Iterable[Any], lr: float = 0.02, momentum: float = 0.95,
        nesterov: bool = True, ns_steps: int = 5, weight_decay: float = 0.01,
        adamw_lr: float = 3e-4, adamw_betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8, block_size: int = 256, use_kahan: bool = False,
        use_compile: bool = True, param_splits: dict[int, tuple[int, ...]] | None = None,
    ) -> None:
        """Validate hyperparameters and initialize parameter groups."""
        if lr <= 0.0 or adamw_lr <= 0.0:
            raise ValueError("lr and adamw_lr must be > 0.")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}.")
        if ns_steps < 1:
            raise ValueError(f"ns_steps must be >= 1, got {ns_steps}.")
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}.")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}.")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {weight_decay}.")
        if not (0.0 <= adamw_betas[0] < 1.0 and 0.0 <= adamw_betas[1] < 1.0):
            raise ValueError(f"adamw_betas must be in [0, 1), got {adamw_betas}.")
        defaults: dict[str, Any] = {
            "lr": lr, "momentum": momentum, "nesterov": nesterov, "ns_steps": ns_steps,
            "weight_decay": weight_decay, "use_muon": False,
            "adamw_lr": adamw_lr, "betas": adamw_betas, "eps": eps,
            "block_size": block_size, "use_kahan": use_kahan,
        }
        self._use_compile = bool(use_compile)
        self._param_splits: dict[int, tuple[int, ...]] = dict(param_splits or {})
        self._scalar_cache: dict[tuple[Any, ...], Tensor] = {}
        super().__init__(params, defaults)

    def _init_muon_state(self, param: Tensor, block_size: int, use_kahan: bool) -> dict[str, Any]:
        """Allocate quantized momentum buffer and optional Kahan compensation buffer."""
        num_blocks = (param.numel() + block_size - 1) // block_size
        state: dict[str, Any] = {
            "buf_q": torch.zeros(param.shape, dtype=torch.int8, device=param.device),
            "buf_scale": torch.zeros(num_blocks, dtype=torch.float32, device=param.device),
        }
        if use_kahan:
            state["comp"] = torch.zeros_like(param)
        return state

    def _init_adamw_state(self, param: Tensor, block_size: int, use_kahan: bool) -> dict[str, Any]:
        """Allocate quantized AdamW moment buffers and optional Kahan compensation buffer."""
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

    def _cached_scalars(self, key: tuple[Any, ...], build_fn: Any) -> Tensor:
        """Return per-step cached device scalar tensor for ``key``."""
        if (cached := self._scalar_cache.get(key)) is not None:
            return cached
        tensor: Tensor = build_fn()
        self._scalar_cache[key] = tensor
        return tensor

    def _muon_step(self, param: Tensor, group: dict[str, Any], group_idx: int = 0) -> None:
        """Update one >=2D matrix parameter using int8 momentum and Newton-Schulz."""
        if (grad := param.grad) is None:
            return
        block_size, use_kahan = group["block_size"], group["use_kahan"]
        state = self.state[param]
        if not state:
            state = self._init_muon_state(param, block_size, use_kahan)
            self.state[param] = state
        out_dim, in_dim = param.size(0), param.numel() // param.size(0)
        if (splits := self._param_splits.get(id(param))) is not None:
            valid = FusedParamSplits.validate(param, splits)
            sc = self._cached_scalars(
                ("ms", param.device, group_idx, valid, in_dim),
                lambda: Muon8BitSplitKernels.split_scalars(group, valid, in_dim, param.device),
            )
            Muon8BitSplitKernels.execute(
                self._use_compile, param, grad, state, sc, group, valid, in_dim, self._apply_update
            )
            return
        scale = math.sqrt(max(1.0, float(out_dim) / float(in_dim)))
        scalars = self._cached_scalars(
            ("m", param.device, group_idx, scale),
            lambda: Muon8BitKernels.muon_scalars(group, scale, param.device),
        )
        args = (param, grad, state["buf_q"], state["buf_scale"], scalars,
                block_size, bool(group["nesterov"]), int(group["ns_steps"]), out_dim > in_dim)
        if use_kahan:
            state["buf_q"], state["buf_scale"], delta = Muon8BitKernels.run_muon_step(self._use_compile, *args)  # noqa: E501
            self._apply_update(param, state, delta, group["lr"], group["weight_decay"], True)
            return
        new_p, state["buf_q"], state["buf_scale"] = Muon8BitKernels.run_muon_apply(self._use_compile, *args)  # noqa: E501
        param.copy_(new_p)

    def _adamw_step(self, param: Tensor, group: dict[str, Any], group_idx: int = 0) -> None:
        """Update one non-Muon parameter using int8 AdamW first and second moments."""
        if (grad := param.grad) is None:
            return
        block_size, use_kahan = group["block_size"], group["use_kahan"]
        state = self.state[param]
        if not state:
            state = self._init_adamw_state(param, block_size, use_kahan)
            self.state[param] = state
        state["step"] += 1
        step_i = int(state["step"])
        scalars = self._cached_scalars(
            ("a", param.device, group_idx, step_i),
            lambda: Muon8BitKernels.adamw_scalars(group, step_i, param.device),
        )
        st_args = (grad, state["m_q"], state["m_scale"], state["v_q"], state["v_scale"], scalars, block_size)  # noqa: E501
        if use_kahan:
            state["m_q"], state["m_scale"], state["v_q"], state["v_scale"], delta = Muon8BitKernels.run_adamw_step(self._use_compile, *st_args)  # noqa: E501
            self._apply_update(param, state, delta, group.get("lr", group["adamw_lr"]), group["weight_decay"], True)  # noqa: E501
            return
        new_p, state["m_q"], state["m_scale"], state["v_q"], state["v_scale"] = Muon8BitKernels.run_adamw_apply(self._use_compile, param, *st_args)  # noqa: E501
        param.copy_(new_p)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load optimizer state while preserving int8 buffers and un-truncated fp32 scales."""
        scale_keys = ("buf_scale", "m_scale", "v_scale")
        raw_scales: dict[int, dict[str, Tensor]] = {}
        for idx, entry in state_dict.get("state", {}).items():
            kept = {
                k: entry[k].detach().float().clone()
                for k in scale_keys if k in entry and isinstance(entry[k], Tensor)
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
            for key in ("buf_q", "m_q"):
                if key in state and state[key].dtype != torch.int8:
                    state[key] = state[key].to(torch.int8)
            if "v_q" in state and state["v_q"].dtype != torch.uint8:
                state["v_q"] = state["v_q"].to(torch.uint8)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        """Perform a single blockwise 8-bit Muon + 8-bit AdamW optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._scalar_cache.clear()
        for group_idx, group in enumerate(self.param_groups):
            use_muon = bool(group.get("use_muon", False))
            for param in group["params"]:
                if use_muon and param.ndim >= 2:
                    self._muon_step(param, group, group_idx)
                else:
                    self._adamw_step(param, group, group_idx)
        return loss
