"""Masked cross-entropy objective returning scalar loss and per-token losses."""

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LOSSES


@LOSSES.register("cross_entropy")
class CrossEntropyLoss(nn.Module):
    """Causal language modeling cross-entropy with ``ignore_index`` and optional ``loss_mask``."""

    input_ports = (
        PortSpec("logits", ("B", "T", "V"), "floating"),
        PortSpec("labels", ("B", "T"), "int64"),
        PortSpec("loss_mask", ("B", "T"), "floating", optional=True),
    )
    output_ports = (
        PortSpec("loss", (), "floating"),
        PortSpec("per_token_loss", ("B", "T"), "floating"),
    )

    def __init__(self, ignore_index: int = -100) -> None:
        """Configure ignored label index."""
        super().__init__()
        self.ignore_index = ignore_index

    def forward(
        self,
        logits: Tensor,
        labels: Tensor,
        loss_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Return ``{"loss": (), "per_token_loss": (B, T)}``."""
        # Step 1: compute unreduced cross-entropy in float32 for numerical stability.
        batch_size, seq_len, vocab_size = logits.shape
        flat_logits = logits.float().reshape(-1, vocab_size)  # (B * T, V)
        flat_labels = labels.long().reshape(-1)  # (B * T,)
        raw_loss = F.cross_entropy(
            flat_logits, flat_labels, ignore_index=self.ignore_index, reduction="none"
        )  # (B * T,)
        per_token = raw_loss.view(batch_size, seq_len)  # (B, T)
        # Step 2: combine ignore_index validity mask with optional user loss_mask.
        valid = (labels != self.ignore_index).float()  # (B, T)
        if loss_mask is not None:
            valid = valid * loss_mask.to(device=valid.device, dtype=valid.dtype)  # (B, T)
        masked_loss = per_token * valid  # (B, T)
        denom = valid.sum().clamp_min(1.0)  # ()
        scalar_loss = masked_loss.sum() / denom  # ()
        return {"loss": scalar_loss, "per_token_loss": masked_loss}
