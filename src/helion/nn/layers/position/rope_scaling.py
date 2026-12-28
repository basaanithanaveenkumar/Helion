"""Explicit RoPE long-context scaling: ABF (base frequency) vs YaRN (NTK-by-parts + mscale)."""

from __future__ import annotations

import math
from typing import Literal

import torch

ScalingMode = Literal["none", "abf", "yarn"]


class RopeScaling:
    """Computes distinct inverse-frequency vectors and attention scale for ABF vs YaRN."""

    def __init__(
        self,
        mode: ScalingMode = "none",
        base_theta: float = 10000.0,
        scale_factor: float = 1.0,
        original_max_seq_len: int = 8192,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
    ) -> None:
        """Validate RoPE scaling mode (``abf`` and ``yarn`` are deliberately distinct)."""
        if mode not in ("none", "abf", "yarn"):
            raise ValueError(f"mode must be 'none', 'abf', or 'yarn', got {mode!r}.")
        if base_theta <= 0.0:
            raise ValueError(f"base_theta must be > 0, got {base_theta}.")
        if scale_factor < 1.0:
            raise ValueError(f"scale_factor must be >= 1.0, got {scale_factor}.")
        if original_max_seq_len < 1:
            raise ValueError(f"original_max_seq_len must be >= 1, got {original_max_seq_len}.")
        self.mode: ScalingMode = mode
        self.base_theta = base_theta
        self.scale_factor = scale_factor
        self.original_max_seq_len = original_max_seq_len
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow

    def _find_dim_bound(self, num_rotations: float, head_dim: int) -> float:
        return (
            head_dim
            * math.log(self.original_max_seq_len / (num_rotations * 2.0 * math.pi))
            / (2.0 * math.log(self.base_theta))
        )

    def attention_scale(self) -> float:
        """Return YaRN length-dependent temperature multiplier ``mscale`` (1.0 for ABF/none)."""
        if self.mode != "yarn" or self.scale_factor <= 1.0:
            return 1.0
        return 0.1 * math.log(self.scale_factor) + 1.0

    def compute_inv_freq(
        self, head_dim: int, device: torch.device | str = "cpu"
    ) -> torch.Tensor:
        """Return inverse-frequency vector ``(head_dim // 2,)`` for the configured scaling mode."""
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(f"head_dim must be a positive even integer, got {head_dim}.")
        exponent = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim
        if self.mode == "none" or self.scale_factor == 1.0:
            return 1.0 / (self.base_theta ** exponent)
        if self.mode == "abf":
            # ABF simply multiplies the RoPE base frequency (no mscale or NTK-by-parts ramp).
            effective_theta = self.base_theta * self.scale_factor
            return 1.0 / (effective_theta ** exponent)
        # YaRN: NTK-by-parts blend between extrapolated (high-freq) and interpolated (low-freq).
        freq_extra = 1.0 / (self.base_theta ** exponent)
        freq_inter = freq_extra / self.scale_factor
        low = max(math.floor(self._find_dim_bound(self.beta_fast, head_dim)), 0)
        high = min(math.ceil(self._find_dim_bound(self.beta_slow, head_dim)), head_dim - 1)
        idx = torch.arange(head_dim // 2, device=device, dtype=torch.float32)
        if low == high:
            high = low + 1
        ramp = ((idx - low) / float(high - low)).clamp(0.0, 1.0)
        extrap_mask = 1.0 - ramp
        return freq_inter * (1.0 - extrap_mask) + freq_extra * extrap_mask
