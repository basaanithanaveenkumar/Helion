"""Memory-efficient DeepSeek MTP loss reusing shared ``lm_head.weight`` via fused linear CE."""

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LOSSES
from helion.losses.objectives.cross_entropy import CrossEntropyLoss
from helion.losses.objectives.fused_linear_cross_entropy import FusedLinearCrossEntropy


@LOSSES.register("fused_mtp_loss")
class FusedMtpLoss(nn.Module):
    """Scores DeepSeek MTP hidden states ``{offset: (B, T, D)}`` against ``lm_head.weight``."""

    input_ports = (
        PortSpec("mtp_hidden_states", ("B", "T", "D"), "floating"),
        PortSpec("weight", ("V", "D"), "floating"),
        PortSpec("labels", ("B", "T"), "int64"),
        PortSpec("loss_mask", ("B", "T"), "floating", optional=True),
    )
    output_ports = (PortSpec("loss", (), "floating"),)

    def __init__(
        self, ignore_index: int = -100, chunk_size: int = 1024, prefer_cce: bool = True
    ) -> None:
        """Configure ignore index, fallback tile size, and optional CCE dispatch."""
        super().__init__()
        self.fused_ce = FusedLinearCrossEntropy(
            ignore_index=ignore_index, chunk_size=chunk_size, prefer_cce=prefer_cce
        )
        self.ce = CrossEntropyLoss(ignore_index=ignore_index)

    def _score_offset(
        self, shifted_h: Tensor, weight: Tensor, shifted_labels: Tensor,
        shifted_mask: Tensor | None, use_fused: bool,
    ) -> Tensor:
        """Compute scalar CE loss for one aligned offset slice."""
        if use_fused:
            out = self.fused_ce(
                shifted_h, weight, shifted_labels, loss_mask=shifted_mask, z_loss_coeff=0.0
            )
            loss = out["loss"]
            assert loss is not None
            return loss  # ()
        logits = F.linear(shifted_h, weight)  # (B, T - shift, V)
        return self.ce(logits, shifted_labels, loss_mask=shifted_mask)["loss"]  # ()

    def _eval_offsets(
        self, mtp_hidden_states: dict[int, Tensor], weight: Tensor, labels: Tensor,
        loss_mask: Tensor | None, use_fused: bool,
    ) -> tuple[dict[int, Tensor], list[Tensor]]:
        """Score every in-range MTP offset ``k`` against labels shifted by ``k - 1``."""
        seq_len = labels.shape[1]
        per_offset: dict[int, Tensor] = {}
        losses: list[Tensor] = []
        for offset, hidden in sorted(mtp_hidden_states.items()):
            shift = offset - 1
            if shift < 0 or shift >= seq_len:
                continue
            shifted_h = hidden[:, : seq_len - shift, :]  # (B, T - shift, D)
            shifted_labels = labels[:, shift:]  # (B, T - shift)
            shifted_mask = loss_mask[:, shift:] if loss_mask is not None else None  # (B, T - shift)
            off_loss = self._score_offset(
                shifted_h, weight, shifted_labels, shifted_mask, use_fused
            )  # ()
            per_offset[offset] = off_loss
            losses.append(off_loss)
        if not losses:
            raise ValueError(f"No valid MTP offsets fit within sequence length {seq_len}.")
        return per_offset, losses

    def forward(
        self, mtp_hidden_states: dict[int, Tensor], weight: Tensor, labels: Tensor,
        loss_mask: Tensor | None = None, coeff: float = 1.0, use_fused: bool = True,
    ) -> dict[str, Any]:
        """Return ``{"loss": (), "raw_loss": (), "per_offset_loss": dict[int, Tensor]}``."""
        # Step 1: validate offset map and scalar loss coefficient.
        if not mtp_hidden_states:
            raise ValueError("mtp_hidden_states must be non-empty.")
        if not math.isfinite(coeff) or coeff < 0.0:
            raise ValueError(f"coeff must be a finite float >= 0, got {coeff!r}.")
        # Step 2: evaluate each offset k predicting labels shifted by (k - 1).
        per_offset, losses = self._eval_offsets(
            mtp_hidden_states, weight, labels, loss_mask, use_fused
        )
        # Step 3: average across active offsets and scale total by coeff.
        raw_mean = torch.stack(losses).mean()  # ()
        scaled_loss = raw_mean * coeff  # ()
        return {"loss": scaled_loss, "raw_loss": raw_mean.detach(), "per_offset_loss": per_offset}
