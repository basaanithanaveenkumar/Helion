"""Multi-Token Prediction (MTP) loss across future offsets 1..n (CE or MiLe Loss)."""

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LOSSES
from helion.losses.objectives.cross_entropy import CrossEntropyLoss
from helion.losses.objectives.mile_loss import MiLeLoss


@LOSSES.register("mtp_loss")
class MtpLoss(nn.Module):
    """Computes masked cross-entropy (or MiLe Loss) at each MTP offset and their mean."""

    input_ports = (
        PortSpec("mtp_logits", ("B", "T", "V"), "floating"),
        PortSpec("labels", ("B", "T"), "int64"),
        PortSpec("loss_mask", ("B", "T"), "floating", optional=True),
    )
    output_ports = (PortSpec("loss", (), "floating"),)

    def __init__(
        self, ignore_index: int = -100, use_mile: bool = False, mile_gamma: float = 1.0,
        mile_detach_entropy: bool = True, mile_normalize_weights: bool = False,
    ) -> None:
        """Configure ignored label index and optional MiLe entropy weighting."""
        super().__init__()
        self.use_mile = bool(use_mile)
        self.mile_gamma = float(mile_gamma)
        self.mile_detach_entropy = bool(mile_detach_entropy)
        self.mile_normalize_weights = bool(mile_normalize_weights)
        self.ce = CrossEntropyLoss(ignore_index=ignore_index)
        self.mile: MiLeLoss | None = (
            MiLeLoss(
                gamma=mile_gamma, ignore_index=ignore_index,
                detach_entropy=mile_detach_entropy, normalize_weights=mile_normalize_weights,
            )
            if self.use_mile else None
        )

    def forward(
        self, mtp_logits: dict[int, Tensor], labels: Tensor, loss_mask: Tensor | None = None
    ) -> dict[str, Any]:
        """Return ``{"loss": (), "per_offset_loss": dict[int, Tensor]}`` plus optional MiLe."""
        if not mtp_logits:
            raise ValueError("mtp_logits must be non-empty.")
        # Step 1: evaluate offset k predicting labels shifted by (k - 1).
        seq_len = labels.shape[1]
        per_offset: dict[int, Tensor] = {}
        losses: list[Tensor] = []
        ent_list: list[Tensor] = []
        wt_list: list[Tensor] = []
        for offset, logits in sorted(mtp_logits.items()):
            shift = offset - 1
            if shift < 0 or shift >= seq_len:
                continue
            shifted_logits = logits[:, : seq_len - shift, :]  # (B, T - shift, V)
            shifted_labels = labels[:, shift:]  # (B, T - shift)
            shifted_mask = loss_mask[:, shift:] if loss_mask is not None else None
            if self.use_mile:
                assert self.mile is not None
                out = self.mile(shifted_logits, shifted_labels, loss_mask=shifted_mask)
                per_offset[offset] = out["ce_loss"].detach()  # ()
                losses.append(out["loss"])  # ()
                ent_list.append(out["entropy_mean"])
                wt_list.append(out["weight_mean"])
            else:
                out_ce = self.ce(shifted_logits, shifted_labels, loss_mask=shifted_mask)
                per_offset[offset] = out_ce["loss"]  # ()
                losses.append(out_ce["loss"])  # ()
        # Step 2: average across all active offsets.
        mean_loss = torch.stack(losses).mean()  # ()
        result: dict[str, Any] = {"loss": mean_loss, "per_offset_loss": per_offset}
        if ent_list and wt_list:
            result["mile_raw_loss"] = mean_loss.detach()
            result["mile_entropy_mean"] = torch.stack(ent_list).mean().detach()
            result["mile_weight_mean"] = torch.stack(wt_list).mean().detach()
        return result
