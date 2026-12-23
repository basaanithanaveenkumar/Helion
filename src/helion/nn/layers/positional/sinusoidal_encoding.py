"""Sinusoidal positional encoding layer (educational alternative to RoPE)."""

import math

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS


@LAYERS.register("sinusoidal_encoding")
class SinusoidalEncoding(nn.Module):
    """Adds fixed sin/cos positional embeddings to ``(B, T, model_dim)`` token embeddings."""

    input_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)
    output_ports = (PortSpec("output", ("B", "T", "D"), "floating"),)

    model_dim: int
    max_seq_len: int
    base: float
    pe_cached: Tensor

    def __init__(
        self,
        model_dim: int,
        max_seq_len: int = 2048,
        base: float = 10000.0,
    ) -> None:
        """Validate even ``model_dim > 0`` and precompute sinusoidal position table."""
        super().__init__()
        if model_dim <= 0 or model_dim % 2 != 0:
            raise ValueError(f"model_dim must be a positive even integer, got {model_dim}.")
        if max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}.")
        if base <= 0.0:
            raise ValueError(f"base must be positive, got {base}.")
        self.model_dim = model_dim
        self.max_seq_len = max_seq_len
        self.base = base
        pe = self._build_table(max_seq_len, device=torch.device("cpu"))
        self.register_buffer("pe_cached", pe, persistent=False)

    def _build_table(self, seq_len: int, device: torch.device) -> Tensor:
        """Compute deterministic sin/cos table of shape ``(seq_len, model_dim)``."""
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)[:, None]  # (T, 1)
        half = self.model_dim // 2
        div_term = torch.exp(
            torch.arange(0, half, device=device, dtype=torch.float32)
            * (-math.log(self.base) / half)
        )  # (D/2,)
        angles = positions * div_term[None, :]  # (T, D/2)
        pe = torch.empty(seq_len, self.model_dim, device=device, dtype=torch.float32)  # (T, D)
        pe[:, 0::2] = torch.sin(angles)
        pe[:, 1::2] = torch.cos(angles)
        return pe

    def forward(self, tokens: Tensor, position_offset: int = 0) -> Tensor:
        """Add sinusoidal encodings to ``tokens`` of shape ``(B, T, model_dim)``."""
        if tokens.ndim != 3 or tokens.shape[-1] != self.model_dim:
            raise ValueError(
                f"Expected tokens of shape (B, T, {self.model_dim}), got {tuple(tokens.shape)}."
            )
        if position_offset < 0:
            raise ValueError(f"position_offset must be >= 0, got {position_offset}.")
        # Step 1: dynamically extend cached table if sequence exceeds cache length.
        end_pos = position_offset + tokens.shape[1]
        if end_pos > self.pe_cached.shape[0]:
            self.pe_cached = self._build_table(end_pos, device=tokens.device)
            self.max_seq_len = end_pos
        # Step 2: slice active positions and add to token embeddings.
        pe_slice = self.pe_cached[position_offset:end_pos].to(
            device=tokens.device, dtype=tokens.dtype
        )[None, :, :]  # (1, T, D)
        return tokens + pe_slice  # (B, T, D)
