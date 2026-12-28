"""Memory-efficient linear cross-entropy + fused z-loss without full (B, T, V) logits."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LOSSES


def _try_import_cce() -> object | None:
    """Return ``cut_cross_entropy.linear_cross_entropy`` if installed, else ``None``."""
    try:
        from cut_cross_entropy import linear_cross_entropy

        return linear_cross_entropy
    except ImportError:
        return None


@LOSSES.register("fused_linear_cross_entropy")
class FusedLinearCrossEntropy(nn.Module):
    """Computes exact CE + z-loss from hidden states and ``lm_head`` weight without full logits.

    Prefers Apple's ``cut-cross-entropy`` (``Apache-2.0``) on CUDA when installed and no custom
    float ``loss_mask`` is supplied; otherwise uses a checkpoint-tiled pure PyTorch fallback that
    computes both CE and ``z_loss = z_loss_coeff * lse**2`` from the same ``logsumexp``.
    """

    input_ports = (
        PortSpec("hidden_states", ("B", "T", "D"), "floating"),
        PortSpec("weight", ("V", "D"), "floating"),
        PortSpec("labels", ("B", "T"), "int64"),
        PortSpec("loss_mask", ("B", "T"), "floating", optional=True),
    )
    output_ports = (
        PortSpec("loss", (), "floating"),
        PortSpec("z_loss", (), "floating"),
        PortSpec("per_token_loss", ("B", "T"), "floating"),
        PortSpec("num_errors", (), "floating"),
    )

    def __init__(
        self,
        ignore_index: int = -100,
        chunk_size: int = 1024,
        prefer_cce: bool = True,
    ) -> None:
        """Configure ignore index, fallback tile size, and optional CCE dispatch."""
        super().__init__()
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
        self.ignore_index = ignore_index
        self.chunk_size = chunk_size
        self.prefer_cce = prefer_cce

    def _tile_sums(
        self, h_chunk: Tensor, weight: Tensor, y_chunk: Tensor, w_chunk: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute exact CE sum, z-loss sum (lse^2), and error count for one token tile."""
        # Step 1: project only this token tile (C, D) @ (D, V) -> (C, V) in fp32.
        logits_c = F.linear(h_chunk, weight).float()  # (C, V)
        # Step 2: compute logsumexp once and reuse for both CE and z-loss.
        lse = torch.logsumexp(logits_c, dim=-1)  # (C,)
        safe_y = y_chunk.clamp(min=0)  # (C,)
        target_logits = logits_c.gather(dim=-1, index=safe_y.unsqueeze(-1)).squeeze(-1)  # (C,)
        ce_tok = (lse - target_logits) * w_chunk  # (C,)
        z_tok = lse.pow(2) * w_chunk  # (C,)
        errs = ((logits_c.detach().argmax(dim=-1) != y_chunk) & (w_chunk > 0)).sum().float()  # ()
        return ce_tok.sum(), z_tok.sum(), errs

    def _forward_chunked(
        self,
        hidden_states: Tensor,
        weight: Tensor,
        labels: Tensor,
        loss_mask: Tensor | None,
        z_loss_coeff: float,
    ) -> dict[str, Tensor]:
        """Checkpoint-tiled exact PyTorch linear CE + fused z-loss (zero full logits)."""
        batch_size, seq_len, dim = hidden_states.shape
        flat_h = hidden_states.reshape(-1, dim)  # (N, D)
        flat_y = labels.long().reshape(-1)  # (N,)
        valid = (labels != self.ignore_index).float()  # (B, T)
        if loss_mask is not None:
            valid = valid * loss_mask.to(device=valid.device, dtype=valid.dtype)  # (B, T)
        flat_w = valid.reshape(-1)  # (N,)
        denom = flat_w.sum().clamp_min(1.0)  # ()

        ce_total = hidden_states.new_zeros((), dtype=torch.float32)  # ()
        z_total = hidden_states.new_zeros((), dtype=torch.float32)  # ()
        err_total = hidden_states.new_zeros((), dtype=torch.float32)  # ()
        use_ckpt = (hidden_states.requires_grad or weight.requires_grad) and torch.is_grad_enabled()
        num_tokens = flat_h.size(0)

        for start in range(0, num_tokens, self.chunk_size):
            end = min(start + self.chunk_size, num_tokens)
            h_c, y_c, w_c = flat_h[start:end], flat_y[start:end], flat_w[start:end]
            if use_ckpt:
                ce_s, z_s, err_s = checkpoint(
                    self._tile_sums, h_c, weight, y_c, w_c, use_reentrant=False
                )
            else:
                ce_s, z_s, err_s = self._tile_sums(h_c, weight, y_c, w_c)
            ce_total = ce_total + ce_s  # ()
            z_total = z_total + z_s  # ()
            err_total = err_total + err_s  # ()

        ce_mean = ce_total / denom  # ()
        z_mean = (z_loss_coeff * z_total / denom) if z_loss_coeff > 0.0 else ce_mean.new_zeros(())
        # Per-token placeholder matches scalar mean when full (B, T) vector is not materialized.
        per_tok = (ce_mean.detach() * valid).to(dtype=torch.float32)  # (B, T)
        return {
            "loss": ce_mean,
            "z_loss": z_mean,
            "per_token_loss": per_tok,
            "num_errors": err_total.detach(),
        }

    def forward(
        self,
        hidden_states: Tensor,
        weight: Tensor,
        labels: Tensor,
        loss_mask: Tensor | None = None,
        z_loss_coeff: float = 0.0,
    ) -> dict[str, Tensor]:
        """Compute exact CE and optional fused z-loss from hidden states and head weight."""
        cce_fn = _try_import_cce() if (self.prefer_cce and hidden_states.is_cuda) else None
        if cce_fn is not None and loss_mask is None:
            # Step 1: Apple cut-cross-entropy computes CE + LSE in SRAM without full logits.
            batch_size, seq_len, dim = hidden_states.shape
            valid = (labels != self.ignore_index).float()  # (B, T)
            ce_mean, lse = cce_fn(  # type: ignore[operator]
                hidden_states,
                weight,
                labels.long(),
                ignore_index=self.ignore_index,
                reduction="mean",
                return_lse=True,
            )
            ce_mean = ce_mean.float()  # ()
            if z_loss_coeff > 0.0:
                denom = valid.sum().clamp_min(1.0)  # ()
                z_mean = z_loss_coeff * (lse.float().pow(2) * valid).sum() / denom  # ()
            else:
                z_mean = ce_mean.new_zeros(())  # ()
            per_tok = (ce_mean.detach() * valid).to(dtype=torch.float32)  # (B, T)
            return {
                "loss": ce_mean,
                "z_loss": z_mean,
                "per_token_loss": per_tok,
                "num_errors": ce_mean.new_zeros(()),
            }
        return self._forward_chunked(hidden_states, weight, labels, loss_mask, z_loss_coeff)
