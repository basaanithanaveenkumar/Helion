"""Memory-efficient DeepSeek MTP loss reusing shared ``lm_head.weight`` (CE or MiLe Loss)."""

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
from helion.losses.objectives.fused_linear_mile_loss import FusedLinearMiLeLoss
from helion.losses.objectives.mile_loss import MiLeLoss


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
        self, ignore_index: int = -100, chunk_size: int = 1024, prefer_cce: bool = True,
        use_mile: bool = False, mile_gamma: float = 1.0,
        mile_detach_entropy: bool = True, mile_normalize_weights: bool = False,
    ) -> None:
        """Configure ignore index, fallback tile size, CCE dispatch, and optional MiLe Loss."""
        super().__init__()
        self.use_mile = bool(use_mile)
        self.mile_gamma = float(mile_gamma)
        self.mile_detach_entropy = bool(mile_detach_entropy)
        self.mile_normalize_weights = bool(mile_normalize_weights)
        self.fused_ce = FusedLinearCrossEntropy(
            ignore_index=ignore_index, chunk_size=chunk_size, prefer_cce=prefer_cce
        )
        self.ce = CrossEntropyLoss(ignore_index=ignore_index)
        self.fused_mile: FusedLinearMiLeLoss | None = (
            FusedLinearMiLeLoss(
                gamma=mile_gamma, ignore_index=ignore_index, chunk_size=chunk_size,
                detach_entropy=mile_detach_entropy, normalize_weights=mile_normalize_weights,
            )
            if self.use_mile else None
        )
        self.mile: MiLeLoss | None = (
            MiLeLoss(
                gamma=mile_gamma, ignore_index=ignore_index, chunk_size=chunk_size,
                detach_entropy=mile_detach_entropy, normalize_weights=mile_normalize_weights,
            )
            if self.use_mile else None
        )

    def _score_offset(
        self, shifted_h: Tensor, weight: Tensor, shifted_labels: Tensor,
        shifted_mask: Tensor | None, use_fused: bool,
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
        """Compute ``(opt_loss, ce_loss, entropy_mean, weight_mean)`` for one offset slice."""
        if self.use_mile:
            if use_fused:
                assert self.fused_mile is not None
                out = self.fused_mile(
                    shifted_h, weight, shifted_labels, loss_mask=shifted_mask, z_loss_coeff=0.0
                )
            else:
                assert self.mile is not None
                logits = F.linear(shifted_h, weight)  # (B, T - shift, V)
                out = self.mile(logits, shifted_labels, loss_mask=shifted_mask)
            opt_l, ce_l = out["loss"], out["ce_loss"]
            assert opt_l is not None and ce_l is not None
            return opt_l, ce_l.detach(), out["entropy_mean"], out["weight_mean"]  # ()
        if use_fused:
            out_ce = self.fused_ce(
                shifted_h, weight, shifted_labels, loss_mask=shifted_mask, z_loss_coeff=0.0
            )
            loss = out_ce["loss"]
            assert loss is not None
            return loss, loss, None, None  # ()
        logits = F.linear(shifted_h, weight)  # (B, T - shift, V)
        loss = self.ce(logits, shifted_labels, loss_mask=shifted_mask)["loss"]  # ()
        return loss, loss, None, None

    def _eval_offsets(
        self, mtp_hidden_states: dict[int, Tensor], weight: Tensor, labels: Tensor,
        loss_mask: Tensor | None, use_fused: bool,
    ) -> tuple[dict[int, Tensor], list[Tensor], list[Tensor], list[Tensor], list[Tensor]]:
        """Score every in-range MTP offset ``k`` against labels shifted by ``k - 1``."""
        seq_len = labels.shape[1]
        per_offset: dict[int, Tensor] = {}
        opt_losses: list[Tensor] = []
        ce_losses: list[Tensor] = []
        ent_list: list[Tensor] = []
        wt_list: list[Tensor] = []
        for offset, hidden in sorted(mtp_hidden_states.items()):
            shift = offset - 1
            if shift < 0 or shift >= seq_len:
                continue
            shifted_h = hidden[:, : seq_len - shift, :]  # (B, T - shift, D)
            shifted_labels = labels[:, shift:]  # (B, T - shift)
            shifted_mask = loss_mask[:, shift:] if loss_mask is not None else None  # (B, T - shift)
            opt_l, ce_l, ent_m, wt_m = self._score_offset(
                shifted_h, weight, shifted_labels, shifted_mask, use_fused
            )
            per_offset[offset] = ce_l
            opt_losses.append(opt_l)
            ce_losses.append(ce_l)
            if ent_m is not None and wt_m is not None:
                ent_list.append(ent_m)
                wt_list.append(wt_m)
        if not opt_losses:
            raise ValueError(f"No valid MTP offsets fit within sequence length {seq_len}.")
        return per_offset, opt_losses, ce_losses, ent_list, wt_list

    def forward(
        self, mtp_hidden_states: dict[int, Tensor], weight: Tensor, labels: Tensor,
        loss_mask: Tensor | None = None, coeff: float = 1.0, use_fused: bool = True,
    ) -> dict[str, Any]:
        """Return ``loss``, unscaled ``raw_loss``, ``per_offset_loss``, and optional MiLe stats."""
        # Step 1: validate offset map and scalar loss coefficient.
        if not mtp_hidden_states:
            raise ValueError("mtp_hidden_states must be non-empty.")
        if not math.isfinite(coeff) or coeff < 0.0:
            raise ValueError(f"coeff must be a finite float >= 0, got {coeff!r}.")
        # Step 2: evaluate each offset k predicting labels shifted by (k - 1).
        per_offset, opt_losses, ce_losses, ent_list, wt_list = self._eval_offsets(
            mtp_hidden_states, weight, labels, loss_mask, use_fused
        )
        # Step 3: average across active offsets and scale optimization loss by coeff.
        opt_mean = torch.stack(opt_losses).mean()  # ()
        ce_mean = torch.stack(ce_losses).mean().detach()  # ()
        out: dict[str, Any] = {
            "loss": opt_mean * coeff, "raw_loss": ce_mean, "per_offset_loss": per_offset,
        }
        if ent_list and wt_list:
            out["mile_raw_loss"] = opt_mean.detach()
            out["mile_entropy_mean"] = torch.stack(ent_list).mean().detach()
            out["mile_weight_mean"] = torch.stack(wt_list).mean().detach()
        return out
