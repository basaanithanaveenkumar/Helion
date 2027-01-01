"""Sinusoidal loop-index and loop-budget conditioner MLP for ELR."""

import math

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS


def _sinusoid(value: float, dim: int, device: torch.device) -> Tensor:
    """Encode a scalar in ``[0, 1]`` as a sinusoidal vector of length ``dim``."""
    half = dim // 2
    idx = torch.arange(half, device=device, dtype=torch.float32)  # (half,)
    freqs = torch.exp(-math.log(10000.0) * idx / half)  # (half,)
    angles = 1000.0 * value * freqs  # (half,)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (dim,)


def _autocast_dtype(device: torch.device) -> torch.dtype | None:
    """Return active autocast dtype for ``device``, or ``None`` when autocast is off."""
    dev_type = device.type
    if torch.amp.is_autocast_available(dev_type) and torch.is_autocast_enabled(dev_type):
        return torch.get_autocast_dtype(dev_type)
    return None


@LAYERS.register("loop_conditioner")
class LoopConditioner(nn.Module):
    """Maps sinusoidal ``(i / k, k / K_max)`` encodings to ``(1, 1, d_cond)``."""

    input_ports = ()
    output_ports = (PortSpec("output", (1, 1, "C"), "floating"),)

    d_cond: int
    emb_dim: int
    max_loops: int

    def __init__(self, d_cond: int = 256, emb_dim: int = 128, max_loops: int = 4) -> None:
        """Initialize the sinusoidal conditioner MLP with default non-zero weights."""
        super().__init__()
        if d_cond <= 0:
            raise ValueError(f"d_cond must be positive, got {d_cond}.")
        if emb_dim <= 0 or emb_dim % 2 != 0:
            raise ValueError(f"emb_dim must be a positive even integer, got {emb_dim}.")
        if max_loops < 1:
            raise ValueError(f"max_loops must be >= 1, got {max_loops}.")
        self.d_cond = d_cond
        self.emb_dim = emb_dim
        self.max_loops = max_loops
        # Keep default (non-zero) initialization so c_i is informative from step 0.
        self.net = nn.Sequential(
            nn.Linear(2 * emb_dim, d_cond),
            nn.SiLU(),
            nn.Linear(d_cond, d_cond),
        )
        self._cond_cache: dict[
            tuple[int, int, int, torch.device, torch.dtype, torch.dtype | None], Tensor
        ] = {}

    def clear_cache(self) -> None:
        """Clear cached inference conditioning vectors."""
        self._cond_cache.clear()

    def train(self, mode: bool = True) -> "LoopConditioner":
        """Clear cached vectors whenever training/eval mode changes."""
        if mode != self.training:
            self._cond_cache.clear()
        return super().train(mode)

    def forward(
        self,
        loop_idx: int,
        total_loops: int,
        max_loops: int | None = None,
    ) -> Tensor:
        """Return ``(1, 1, d_cond)`` conditioning vector for ``loop_idx`` of ``total_loops``."""
        k_max = self.max_loops if max_loops is None else max_loops
        if not (1 <= loop_idx <= total_loops <= k_max):
            raise ValueError(
                f"Expected 1 <= loop_idx <= total_loops <= {k_max}, "
                f"got loop_idx={loop_idx}, total_loops={total_loops}."
            )
        # Step 1: reuse cached conditioning vector during eval/no_grad inference.
        first_linear = self.net[0]
        assert isinstance(first_linear, nn.Linear)
        weight = first_linear.weight
        use_cache = not self.training and not torch.is_grad_enabled()
        ac_dtype = _autocast_dtype(weight.device) if use_cache else None
        cache_key = (loop_idx, total_loops, k_max, weight.device, weight.dtype, ac_dtype)
        if use_cache and cache_key in self._cond_cache:
            return self._cond_cache[cache_key]
        # Step 2: encode relative step (i / k) and normalized budget (k / K_max).
        step_emb = _sinusoid(loop_idx / total_loops, self.emb_dim, weight.device)  # (emb_dim,)
        budget_emb = _sinusoid(total_loops / k_max, self.emb_dim, weight.device)  # (emb_dim,)
        features = torch.cat([step_emb, budget_emb], dim=-1).to(dtype=weight.dtype)  # (2*emb_dim,)
        # Step 3: project sinusoidal features through the SiLU MLP.
        cond = self.net(features).view(1, 1, self.d_cond)  # (1, 1, d_cond)
        if use_cache:
            cached = cond.detach()
            self._cond_cache[cache_key] = cached
            return cached
        return cond
