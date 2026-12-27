"""Optional logit z-loss regularizer to prevent uncontrolled logit growth."""

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LOSSES


@LOSSES.register("z_loss")
class ZLoss(nn.Module):
    """Penalizes squared log-partition function ``coeff * mean_valid(logsumexp(logits, -1)^2)``."""

    input_ports = (
        PortSpec("logits", ("...", "V"), "floating"),
        PortSpec("labels", ("...",), "int64", optional=True),
        PortSpec("loss_mask", ("...",), "floating", optional=True),
    )
    output_ports = (PortSpec("loss", (), "floating"),)

    coeff: float
    ignore_index: int

    def __init__(
        self, coeff: float = 1e-4, ignore_index: int = -100, chunk_size: int = 1024
    ) -> None:
        """Validate non-negative z-loss coefficient, ignore index, and fp32 chunk size."""
        super().__init__()
        if coeff < 0.0:
            raise ValueError(f"coeff must be >= 0, got {coeff}.")
        self.coeff = coeff
        self.ignore_index = ignore_index
        self.chunk_size = chunk_size

    def forward(
        self,
        logits: Tensor,
        labels: Tensor | None = None,
        loss_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Return ``{"loss": ()}`` bounding logit magnitude over non-ignored tokens."""
        # Step 1: compute log-partition function in float32 (chunked to cap peak VRAM).
        flat = logits.reshape(-1, logits.shape[-1])  # (N, V)
        num_tokens = int(flat.shape[0])
        if self.chunk_size > 0 and num_tokens > self.chunk_size:
            chunks = [
                torch.logsumexp(flat[s : s + self.chunk_size].float(), dim=-1).pow(2)
                for s in range(0, num_tokens, self.chunk_size)
            ]
            z_sq = torch.cat(chunks, dim=0).view(logits.shape[:-1])  # (...,)
        else:
            z_sq = torch.logsumexp(logits.float(), dim=-1).pow(2)  # (...,)
        # Step 2: mask out ignored/padded tokens when labels or loss_mask are provided.
        if labels is not None or loss_mask is not None:
            valid = (
                (labels != self.ignore_index).float()
                if labels is not None
                else torch.ones_like(z_sq)
            )  # (...,)
            if loss_mask is not None:
                valid = valid * loss_mask.float()  # (...,)
            mean_z_sq = (z_sq * valid).sum() / valid.sum().clamp_min(1.0)  # ()
        else:
            mean_z_sq = z_sq.mean()  # ()
        # Step 3: scale by coefficient (use coeff=1.0 when weighted in `total`).
        loss = self.coeff * mean_z_sq  # ()
        return {"loss": loss}
