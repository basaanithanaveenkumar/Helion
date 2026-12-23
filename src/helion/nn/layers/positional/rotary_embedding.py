"""Rotary positional embedding (RoPE) layer."""

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS


@LAYERS.register("rotary_embedding")
class RotaryEmbedding(nn.Module):
    """Apply half-split rotary positional embeddings to ``(B, H, T, head_dim)`` tensors."""

    input_ports = (PortSpec("tokens", ("B", "H", "T", "d"), "floating"),)
    output_ports = (PortSpec("output", ("B", "H", "T", "d"), "floating"),)

    head_dim: int
    max_seq_len: int
    base: float
    inv_freq: Tensor
    cos_cached: Tensor
    sin_cached: Tensor

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 2048,
        base: float = 10000.0,
    ) -> None:
        """Initialize cached cosine and sine frequency tables."""
        super().__init__()
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(f"head_dim must be a positive even integer, got {head_dim}.")
        if max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}.")
        if base <= 0:
            raise ValueError(f"base must be positive, got {base}.")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.base = base
        half_dim = head_dim // 2
        freq_indices = torch.arange(0, half_dim, dtype=torch.float32)  # (d/2,)
        inv_freq = base ** (-freq_indices / half_dim)  # (d/2,)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        cos_cached, sin_cached = self._build_tables(max_seq_len, inv_freq)
        self.register_buffer("cos_cached", cos_cached, persistent=False)
        self.register_buffer("sin_cached", sin_cached, persistent=False)

    def _build_tables(self, seq_len: int, inv_freq: Tensor) -> tuple[Tensor, Tensor]:
        """Build cosine and sine tables of shape ``(seq_len, head_dim // 2)``."""
        positions = torch.arange(seq_len, device=inv_freq.device, dtype=torch.float32)  # (T,)
        angles = torch.outer(positions, inv_freq)  # (T, d/2)
        return torch.cos(angles), torch.sin(angles)

    def _extend_cache(self, required_len: int) -> None:
        """Dynamically extend cached cos/sin tables when ``required_len`` exceeds cache."""
        if required_len <= self.cos_cached.shape[0]:
            return
        cos_cached, sin_cached = self._build_tables(required_len, self.inv_freq)
        self.cos_cached = cos_cached
        self.sin_cached = sin_cached
        self.max_seq_len = required_len

    def forward(self, tokens: Tensor, position_offset: int = 0) -> Tensor:
        """Rotate ``tokens`` of shape ``(B, H, T, head_dim)`` starting at ``position_offset``."""
        # Step 1: validate input shape and position offset.
        if tokens.ndim != 4 or tokens.shape[-1] != self.head_dim:
            raise ValueError(
                f"Expected tokens of shape (B, H, T, {self.head_dim}), "
                f"got {tuple(tokens.shape)}."
            )
        if position_offset < 0:
            raise ValueError(f"position_offset must be >= 0, got {position_offset}.")
        seq_len = tokens.shape[2]
        end_pos = position_offset + seq_len
        # Step 2: extend cache if needed and slice cos/sin for the active positions.
        self._extend_cache(end_pos)
        cos = self.cos_cached[position_offset:end_pos].to(
            device=tokens.device, dtype=tokens.dtype
        )[None, None, :, :]  # (1, 1, T, d/2)
        sin = self.sin_cached[position_offset:end_pos].to(
            device=tokens.device, dtype=tokens.dtype
        )[None, None, :, :]  # (1, 1, T, d/2)
        # Step 3: apply half-split rotation [x1*cos - x2*sin, x2*cos + x1*sin].
        half_dim = self.head_dim // 2
        x_first = tokens[..., :half_dim]  # (B, H, T, d/2)
        x_second = tokens[..., half_dim:]  # (B, H, T, d/2)
        rotated_first = x_first * cos - x_second * sin  # (B, H, T, d/2)
        rotated_second = x_second * cos + x_first * sin  # (B, H, T, d/2)
        return torch.cat([rotated_first, rotated_second], dim=-1)  # (B, H, T, d)
