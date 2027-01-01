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
        """Compute temperature-scaled KL divergence per token in fp32 tiles."""
        # Step 1: flatten batch/sequence dimensions and detach teacher logits.
        batch_size, seq_len, vocab_size = student_logits.shape
        flat_s = student_logits.reshape(-1, vocab_size)  # (N, V)
        flat_t = teacher_logits.detach().reshape(-1, vocab_size)  # (N, V)
        inv_temp = 1.0 / self.temperature  # scalar scale
        temp_sq = self.temperature ** 2  # gradient rescaling factor T^2
        total = flat_s.size(0)
        # Step 2: compute KL in chunks when sequence exceeds chunk_size.
        if self.chunk_size > 0 and total > self.chunk_size:
            chunks: list[Tensor] = []
            for start in range(0, total, self.chunk_size):
                end = start + self.chunk_size
                s_scaled = flat_s[start:end].float() * inv_temp  # (C, V)
                t_scaled = flat_t[start:end].float() * inv_temp  # (C, V)
                s_log_probs = F.log_softmax(s_scaled, dim=-1)  # (C, V)
                t_probs = F.softmax(t_scaled, dim=-1)  # (C, V)
                kl_vocab = F.kl_div(s_log_probs, t_probs, reduction="none")  # (C, V)
                kl_tok = kl_vocab.sum(dim=-1) * temp_sq  # (C,)
                chunks.append(kl_tok)  # (C,)
            return torch.cat(chunks, dim=0).view(batch_size, seq_len)  # (B, T)
        # Step 3: single-pass path when all tokens fit in one chunk.
        s_scaled = flat_s.float() * inv_temp  # (N, V)
        t_scaled = flat_t.float() * inv_temp  # (N, V)
        s_log_probs = F.log_softmax(s_scaled, dim=-1)  # (N, V)
        t_probs = F.softmax(t_scaled, dim=-1)  # (N, V)
        kl_vocab = F.kl_div(s_log_probs, t_probs, reduction="none")  # (N, V)
        kl_tok = kl_vocab.sum(dim=-1) * temp_sq  # (N,)
        return kl_tok.view(batch_size, seq_len)  # (B, T)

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
