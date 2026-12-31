"""Chunked forward/reverse KL distillation loss supporting hidden-state lm_head projection."""

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LOSSES


@LOSSES.register("chunked_kl_distill_loss")
class ChunkedKlDistillLoss(nn.Module):
    """Computes masked forward or reverse KL in token chunks to avoid full (B, T, V) logits."""

    input_ports = (
        PortSpec("student_logits", ("B", "T", "V"), "floating", optional=True),
        PortSpec("teacher_logits", ("B", "T", "V"), "floating", optional=True),
        PortSpec("student_hidden", ("B", "T", "D"), "floating", optional=True),
        PortSpec("teacher_hidden", ("B", "T", "D"), "floating", optional=True),
        PortSpec("lm_head_weight", ("V", "D"), "floating", optional=True),
        PortSpec("labels", ("B", "T"), "int64", optional=True),
        PortSpec("loss_mask", ("B", "T"), "floating", optional=True),
    )
    output_ports = (
        PortSpec("loss", (), "floating"),
        PortSpec("per_token_loss", ("B", "T"), "floating"),
    )

    def __init__(
        self,
        kl_mode: Literal["forward", "reverse"] = "forward",
        temperature: float = 1.0,
        ignore_index: int = -100,
        chunk_size: int = 1024,
    ) -> None:
        """Validate mode, temperature, ignore index, and token chunk size."""
        super().__init__()
        if kl_mode not in ("forward", "reverse"):
            raise ValueError(f"kl_mode must be 'forward' or 'reverse', got {kl_mode!r}.")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0.0, got {temperature!r}.")
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size!r}.")
        self.kl_mode = kl_mode
        self.temperature = float(temperature)
        self.ignore_index = int(ignore_index)
        self.chunk_size = int(chunk_size)

    def _kl_from_logits(self, s_logits: Tensor, t_logits: Tensor) -> Tensor:
        inv_temp = 1.0 / self.temperature
        temp_sq = self.temperature ** 2
        s_scaled = s_logits.float() * inv_temp  # (C, V)
        t_scaled = t_logits.detach().float() * inv_temp  # (C, V)
        s_log_p = F.log_softmax(s_scaled, dim=-1)  # (C, V)
        t_log_p = F.log_softmax(t_scaled, dim=-1)  # (C, V)
        if self.kl_mode == "forward":
            t_p = t_log_p.exp()  # (C, V)
            return F.kl_div(s_log_p, t_p, reduction="none").sum(dim=-1) * temp_sq  # (C,)
        s_p = s_log_p.exp()  # (C, V)
        return (s_p * (s_log_p - t_log_p)).sum(dim=-1) * temp_sq  # (C,)

    def _hidden_chunk_kl(
        self, s_h: Tensor, t_h: Tensor, weight: Tensor, w_chunk: Tensor
    ) -> tuple[Tensor, Tensor]:
        s_logits = F.linear(s_h, weight)  # (C, V)
        with torch.no_grad():
            t_logits = F.linear(t_h.detach(), weight.detach())  # (C, V)
        kl_tok = self._kl_from_logits(s_logits, t_logits) * w_chunk  # (C,)
        return kl_tok.sum(), kl_tok.detach()

    def _build_valid_mask(
        self, shape: tuple[int, int], device: torch.device,
        labels: Tensor | None, loss_mask: Tensor | None,
    ) -> Tensor:
        if labels is not None:
            valid = (labels != self.ignore_index).to(device=device, dtype=torch.float32)  # (B, T)
        else:
            valid = torch.ones(shape, device=device, dtype=torch.float32)  # (B, T)
        if loss_mask is not None:
            valid = valid * loss_mask.to(device=device, dtype=torch.float32)  # (B, T)
        return valid

    def _forward_hidden(
        self, s_h: Tensor, t_h: Tensor, weight: Tensor, valid: Tensor
    ) -> dict[str, Tensor]:
        batch_size, seq_len, dim = s_h.shape
        flat_s = s_h.reshape(-1, dim)  # (N, D)
        flat_t = t_h.detach().reshape(-1, dim)  # (N, D)
        flat_w = valid.reshape(-1)  # (N,)
        total_kl = s_h.new_zeros((), dtype=torch.float32)  # ()
        tok_chunks: list[Tensor] = []
        use_ckpt = (s_h.requires_grad or weight.requires_grad) and torch.is_grad_enabled()
        for start in range(0, flat_s.size(0), self.chunk_size):
            end = min(start + self.chunk_size, flat_s.size(0))
            sc, tc, wc = flat_s[start:end], flat_t[start:end], flat_w[start:end]
            if use_ckpt:
                kl_sum, kl_det = checkpoint(
                    self._hidden_chunk_kl, sc, tc, weight, wc, use_reentrant=False
                )
            else:
                kl_sum, kl_det = self._hidden_chunk_kl(sc, tc, weight, wc)
            total_kl = total_kl + kl_sum  # ()
            tok_chunks.append(kl_det)
        denom = flat_w.sum().clamp_min(1.0)  # ()
        per_token = torch.cat(tok_chunks, dim=0).view(batch_size, seq_len)  # (B, T)
        return {"loss": total_kl / denom, "per_token_loss": per_token}

    def _forward_logits(
        self, s_logits: Tensor, t_logits: Tensor, valid: Tensor
    ) -> dict[str, Tensor]:
        batch_size, seq_len, vocab = s_logits.shape
        flat_s = s_logits.reshape(-1, vocab)  # (N, V)
        flat_t = t_logits.detach().reshape(-1, vocab)  # (N, V)
        flat_w = valid.reshape(-1)  # (N,)
        chunks: list[Tensor] = []
        for start in range(0, flat_s.size(0), self.chunk_size):
            end = min(start + self.chunk_size, flat_s.size(0))
            kl_c = self._kl_from_logits(flat_s[start:end], flat_t[start:end])  # (C,)
            chunks.append(kl_c * flat_w[start:end])
        per_token = torch.cat(chunks, dim=0).view(batch_size, seq_len)  # (B, T)
        denom = flat_w.sum().clamp_min(1.0)  # ()
        return {"loss": per_token.sum() / denom, "per_token_loss": per_token.detach()}

    def forward(
        self, student_logits: Tensor | None = None, teacher_logits: Tensor | None = None,
        student_hidden: Tensor | None = None, teacher_hidden: Tensor | None = None,
        lm_head_weight: Tensor | None = None, labels: Tensor | None = None,
        loss_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Return ``{"loss": (), "per_token_loss": (B, T)}`` from hidden states or logits."""
        # Step 1: validate input mode (hidden-state projection vs precomputed logits).
        has_hidden = student_hidden is not None and teacher_hidden is not None
        has_logits = student_logits is not None and teacher_logits is not None
        if has_hidden and lm_head_weight is not None:
            assert student_hidden is not None and teacher_hidden is not None
            if student_hidden.shape != teacher_hidden.shape:
                raise ValueError(
                    f"student_hidden shape {tuple(student_hidden.shape)} != "
                    f"teacher_hidden shape {tuple(teacher_hidden.shape)}."
                )
            # Step 2: build valid token mask and accumulate chunked lm_head KL.
            shape = (student_hidden.size(0), student_hidden.size(1))
            valid = self._build_valid_mask(shape, student_hidden.device, labels, loss_mask)  # (B, T)  # noqa: E501
            return self._forward_hidden(student_hidden, teacher_hidden, lm_head_weight, valid)
        if has_logits:
            assert student_logits is not None and teacher_logits is not None
            if student_logits.shape != teacher_logits.shape:
                raise ValueError(
                    f"student_logits shape {tuple(student_logits.shape)} != "
                    f"teacher_logits shape {tuple(teacher_logits.shape)}."
                )
            shape = (student_logits.size(0), student_logits.size(1))
            valid = self._build_valid_mask(shape, student_logits.device, labels, loss_mask)  # (B, T)  # noqa: E501
            return self._forward_logits(student_logits, teacher_logits, valid)
        raise ValueError(
            "Provide either (student_hidden, teacher_hidden, lm_head_weight) "
            "or (student_logits, teacher_logits)."
        )
