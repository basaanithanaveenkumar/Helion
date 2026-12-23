"""Multi-Token Prediction (MTP) loss across future offsets 1..n."""

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LOSSES
from helion.losses.objectives.cross_entropy import CrossEntropyLoss


@LOSSES.register("mtp_loss")
class MtpLoss(nn.Module):
    """Computes masked cross-entropy at each MTP offset and their mean."""

    input_ports = (
        PortSpec("mtp_logits", ("B", "T", "V"), "floating"),
        PortSpec("labels", ("B", "T"), "int64"),
        PortSpec("loss_mask", ("B", "T"), "floating", optional=True),
    )
    output_ports = (PortSpec("loss", (), "floating"),)

    def __init__(self, ignore_index: int = -100) -> None:
        """Configure ignored label index."""
        super().__init__()
        self.ce = CrossEntropyLoss(ignore_index=ignore_index)

    def forward(
        self,
        mtp_logits: dict[int, Tensor],
        labels: Tensor,
        loss_mask: Tensor | None = None,
    ) -> dict[str, Any]:
        """Return ``{"loss": (), "per_offset_loss": dict[int, Tensor]}``."""
        if not mtp_logits:
            raise ValueError("mtp_logits must be non-empty.")
        # Step 1: evaluate offset k predicting labels shifted by (k - 1).
        seq_len = labels.shape[1]
        per_offset: dict[int, Tensor] = {}
        losses: list[Tensor] = []
        for offset, logits in sorted(mtp_logits.items()):
            shift = offset - 1
            if shift < 0 or shift >= seq_len:
                continue
            shifted_logits = logits[:, : seq_len - shift, :]  # (B, T - shift, V)
            shifted_labels = labels[:, shift:]  # (B, T - shift)
            shifted_mask = loss_mask[:, shift:] if loss_mask is not None else None
            out = self.ce(shifted_logits, shifted_labels, loss_mask=shifted_mask)
            per_offset[offset] = out["loss"]  # ()
            losses.append(out["loss"])
        # Step 2: average across all active offsets.
        mean_loss = torch.stack(losses).mean()  # ()
        return {"loss": mean_loss, "per_offset_loss": per_offset}
