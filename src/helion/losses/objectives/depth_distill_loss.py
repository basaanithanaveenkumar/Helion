"""Temperature-scaled KL depth distillation loss for looped transformers."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LOSSES


@LOSSES.register("depth_distill_loss")
class DepthDistillLoss(nn.Module):
    """KL divergence from high-loop teacher logits to low-loop student logits."""

    input_ports = (
        PortSpec("student_logits", ("B", "T", "V"), "floating"),
        PortSpec("teacher_logits", ("B", "T", "V"), "floating"),
        PortSpec("labels", ("B", "T"), "int64", optional=True),
        PortSpec("loss_mask", ("B", "T"), "floating", optional=True),
    )
    output_ports = (
        PortSpec("loss", (), "floating"),
        PortSpec("per_token_loss", ("B", "T"), "floating"),
    )

    def __init__(
        self, temperature: float = 1.0, ignore_index: int = -100, chunk_size: int = 1024
    ) -> None:
        """Validate temperature and configure ignored target index and chunk size."""
        super().__init__()
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0.0, got {temperature!r}.")
        self.temperature = float(temperature)
        self.ignore_index = int(ignore_index)
        self.chunk_size = int(chunk_size)

    def _chunked_kl(self, student_logits: Tensor, teacher_logits: Tensor) -> Tensor:
        batch_size, seq_len, vocab_size = student_logits.shape
        flat_s = student_logits.reshape(-1, vocab_size)  # (B * T, V)
        flat_t = teacher_logits.detach().reshape(-1, vocab_size)  # (B * T, V)
        inv_temp, temp_sq = 1.0 / self.temperature, self.temperature ** 2
        total = flat_s.size(0)
        if self.chunk_size > 0 and total > self.chunk_size:
            chunks = []
            for start in range(0, total, self.chunk_size):
                s_lp = F.log_softmax(flat_s[start : start + self.chunk_size].float() * inv_temp, -1)
                t_p = F.softmax(flat_t[start : start + self.chunk_size].float() * inv_temp, -1)
                chunks.append(F.kl_div(s_lp, t_p, reduction="none").sum(dim=-1) * temp_sq)
            return torch.cat(chunks, dim=0).view(batch_size, seq_len)  # (B, T)
        s_lp = F.log_softmax(flat_s.float() * inv_temp, dim=-1)  # (B * T, V)
        t_p = F.softmax(flat_t.float() * inv_temp, dim=-1)  # (B * T, V)
        return (F.kl_div(s_lp, t_p, reduction="none").sum(dim=-1) * temp_sq).view(
            batch_size, seq_len
        )  # (B, T)

    def forward(
        self,
        student_logits: Tensor,
        teacher_logits: Tensor,
        labels: Tensor | None = None,
        loss_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Return ``{"loss": (), "per_token_loss": (B, T)}``."""
        # Step 1: validate shapes and compute chunked fp32 KL divergence scaled by T^2.
        if student_logits.shape != teacher_logits.shape:
            raise ValueError(
                f"student_logits shape {tuple(student_logits.shape)} does not match "
                f"teacher_logits shape {tuple(teacher_logits.shape)}."
            )
        kl_per_token = self._chunked_kl(student_logits, teacher_logits)  # (B, T)
        # Step 2: mask to valid target tokens and average strictly over valid positions.
        batch_size, seq_len = kl_per_token.shape
        if labels is not None:
            valid = (labels != self.ignore_index).to(
                device=kl_per_token.device, dtype=kl_per_token.dtype
            )  # (B, T)
        else:
            valid = torch.ones(
                (batch_size, seq_len), device=kl_per_token.device, dtype=kl_per_token.dtype
            )  # (B, T)
        if loss_mask is not None:
            valid = valid * loss_mask.to(
                device=valid.device, dtype=valid.dtype
            )  # (B, T)
        masked_kl = kl_per_token * valid  # (B, T)
        denom = valid.sum().clamp_min(1.0)  # ()
        scalar_loss = masked_kl.sum() / denom  # ()
        return {"loss": scalar_loss, "per_token_loss": masked_kl}
