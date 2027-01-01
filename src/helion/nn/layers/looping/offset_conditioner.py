"""Sinusoidal offset-index conditioner MLP for shared-weight looped MTP heads."""

import math

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS
from helion.nn.layers.looping.loop_conditioner import _autocast_dtype, _sinusoid
from helion.nn.layers.normalization.rms_norm import RMSNorm


def _validate_positive_int(name: str, value: object) -> None:
    """Raise ``ValueError`` if ``value`` is a bool, non-int, or less than 1."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive int (not bool), got {value!r}.")


@LAYERS.register("offset_conditioner")
class OffsetConditioner(nn.Module):
    """Maps sinusoidal ``(offset_idx + 1) / num_offsets`` encodings to ``(o_norm, o_cond)``."""

    input_ports = ()
    output_ports = (
        PortSpec("offset_embed", (1, 1, "O"), "floating"),
        PortSpec("offset_cond", (1, 1, "C"), "floating"),
    )

    offset_dim: int
    d_cond: int
    emb_dim: int
    norm_eps: float

    def __init__(
        self,
        offset_dim: int = 512,
        d_cond: int = 256,
        emb_dim: int = 128,
        norm_eps: float = 1e-6,
    ) -> None:
        """Build sinusoidal MLP, RMSNorm, and zero-init projection into ``LoopConditioner``."""
        super().__init__()
        _validate_positive_int("offset_dim", offset_dim)
        _validate_positive_int("d_cond", d_cond)
        _validate_positive_int("emb_dim", emb_dim)
        if emb_dim % 2 != 0:
            raise ValueError(f"emb_dim must be a positive even integer, got {emb_dim}.")
        if isinstance(norm_eps, bool) or not math.isfinite(norm_eps) or norm_eps <= 0.0:
            raise ValueError(f"norm_eps must be finite and > 0, got {norm_eps!r}.")
        self.offset_dim = offset_dim
        self.d_cond = d_cond
        self.emb_dim = emb_dim
        self.norm_eps = float(norm_eps)
        self.net = nn.Sequential(
            nn.Linear(emb_dim, offset_dim),
            nn.SiLU(),
            nn.Linear(offset_dim, offset_dim),
        )
        self.norm = RMSNorm(offset_dim, eps=self.norm_eps)
        self.cond_proj = nn.Linear(offset_dim, d_cond, bias=False)
        # Zero-init so offset_cond starts as an exact no-op added to LoopConditioner output.
        nn.init.zeros_(self.cond_proj.weight)
        self._cache: dict[
            tuple[int, int, torch.device, torch.dtype, torch.dtype | None], tuple[Tensor, Tensor]
        ] = {}

    def clear_cache(self) -> None:
        """Clear cached eval/no_grad offset conditioning tensors."""
        self._cache.clear()

    def train(self, mode: bool = True) -> "OffsetConditioner":
        """Clear cached tensors whenever training/eval mode changes."""
        if mode != self.training:
            self._cache.clear()
        return super().train(mode)

    def forward(self, offset_idx: int, num_offsets: int) -> tuple[Tensor, Tensor]:
        """Return ``(offset_embed (1, 1, O), offset_cond (1, 1, C))`` for an MTP offset."""
        # Step 1: validate non-bool integer bounds 0 <= offset_idx < num_offsets.
        if isinstance(num_offsets, bool) or not isinstance(num_offsets, int) or num_offsets < 1:
            raise ValueError(f"num_offsets must be an int >= 1 (not bool), got {num_offsets!r}.")
        if (
            isinstance(offset_idx, bool)
            or not isinstance(offset_idx, int)
            or not (0 <= offset_idx < num_offsets)
        ):
            raise ValueError(
                f"Expected 0 <= offset_idx < {num_offsets} (not bool), got {offset_idx!r}."
            )
        # Step 2: reuse detached cache during eval/no_grad inference.
        first_linear = self.net[0]
        assert isinstance(first_linear, nn.Linear)
        weight = first_linear.weight
        use_cache = not self.training and not torch.is_grad_enabled()
        ac_dtype = _autocast_dtype(weight.device) if use_cache else None
        cache_key = (offset_idx, num_offsets, weight.device, weight.dtype, ac_dtype)
        if use_cache and cache_key in self._cache:
            return self._cache[cache_key]
        # Step 3: encode normalized offset position with sinusoidal features.
        norm_pos = (offset_idx + 1) / num_offsets  # scalar in (0, 1]
        raw_features = _sinusoid(norm_pos, self.emb_dim, weight.device)  # (emb_dim,)
        features = raw_features.to(dtype=weight.dtype)  # (emb_dim,)
        # Step 4: apply SiLU MLP, RMSNorm, and zero-init LoopConditioner projection.
        mlp_out = self.net(features)  # (O,)
        raw_offset = mlp_out.view(1, 1, self.offset_dim)  # (1, 1, O)
        o_norm = self.norm(raw_offset)  # (1, 1, O)
        o_cond = self.cond_proj(o_norm)  # (1, 1, C)
        if use_cache:
            cached = (o_norm.detach(), o_cond.detach())
            self._cache[cache_key] = cached
            return cached
        return o_norm, o_cond
