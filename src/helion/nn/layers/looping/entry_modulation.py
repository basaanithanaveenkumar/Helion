"""ELR loop-entry modulation for recurrent state stabilization."""

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS


@LAYERS.register("entry_modulation")
class EntryModulation(nn.Module):
    """Applies conditioned RMS scaling and input re-injection for loops ``i >= 2``."""

    input_ports = (
        PortSpec("s_tilde", ("B", "T", "D"), "floating"),
        PortSpec("h_in", ("B", "T", "D"), "floating"),
        PortSpec("cond", (1, 1, "C"), "floating"),
    )
    output_ports = (PortSpec("output", ("B", "T", "D"), "floating"),)

    model_dim: int
    d_cond: int
    eps: float

    def __init__(
        self, model_dim: int, d_cond: int = 256, eps: float = 1e-6, loop1_scale: float = 1.0,
        use_shift: bool = False,
    ) -> None:
        """Initialize zero-init conditioned scale/re-injection (and optional shift) projections."""
        super().__init__()
        if model_dim <= 0:
            raise ValueError(f"model_dim must be positive, got {model_dim}.")
        if d_cond <= 0:
            raise ValueError(f"d_cond must be positive, got {d_cond}.")
        if loop1_scale <= 0:
            raise ValueError(f"loop1_scale must be positive, got {loop1_scale}.")
        self.model_dim = model_dim
        self.d_cond = d_cond
        self.eps = eps
        self.loop1_scale = loop1_scale
        self.scale = nn.Linear(d_cond, model_dim, bias=False)
        self.reinject = nn.Linear(d_cond, model_dim, bias=False)
        self.use_shift = use_shift
        if use_shift:
            # Paper mu_e(c): zero-init so enabling it leaves the function unchanged at step 0.
            self.shift = nn.Linear(d_cond, model_dim, bias=False)
            nn.init.zeros_(self.shift.weight)
        # Zero-init so entry modulation starts as pure RMS-normalized s_tilde.
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.reinject.weight)

    def forward(
        self,
        s_tilde: Tensor,
        h_in: Tensor,
        cond: Tensor,
        loop_idx: int = 2,
    ) -> Tensor:
        """Return ``s_tilde`` on loop 1; conditioned RMS-scaled sum + anchor for ``i >= 2``."""
        if s_tilde.shape != h_in.shape:
            raise ValueError(f"Shape mismatch: s_tilde={s_tilde.shape}, h_in={h_in.shape}.")
        if loop_idx < 1:
            raise ValueError(f"loop_idx must be >= 1, got {loop_idx}.")
        # Step 1: default loop1_scale=1.0 gives exact paper z_1=2*h_in; set 0.5 for z_1=h_in.
        if loop_idx == 1:
            return self.loop1_scale * s_tilde  # (B, T, D)
        # Step 2: compute RMS normalization in float32 for bf16/fp16 stability.
        x_fp32 = s_tilde.float()  # (B, T, D)
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)  # (B, T, 1)
        normed = (x_fp32 * inv_rms).to(dtype=s_tilde.dtype)  # (B, T, D)
        # Step 3: apply conditioned scaling and input anchor re-injection.
        gain = 1.0 + self.scale(cond)  # (1, 1, D)
        anchor_weight = self.reinject(cond)  # (1, 1, D)
        out = gain * normed + anchor_weight * h_in  # (B, T, D)
        if self.use_shift:
            out = out + self.shift(cond)  # (B, T, D) + (1, 1, D) loop-dependent shift mu_e(c)
        return out  # (B, T, D)

    def _load_from_state_dict(self, state_dict: dict, prefix: str, *args: object, **kwargs: object) -> None:  # noqa: E501
        """Warm-start pre-shift checkpoints: a missing zero-init ``shift`` head loads as zeros."""
        key = f"{prefix}shift.weight"
        if self.use_shift and key not in state_dict:
            state_dict[key] = torch.zeros_like(self.shift.weight)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
