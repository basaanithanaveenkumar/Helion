"""Memory-efficient checkpoint-tiled linear MiLe Loss + fused z-loss (zero full logits)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LOSSES
from helion.losses.objectives.mile_loss import _validate_mile_params


@LOSSES.register("fused_linear_mile_loss")
class FusedLinearMiLeLoss(nn.Module):
    """Computes exact MiLe Loss, CE, z-loss, entropy, and argmax errors from hidden states."""

    input_ports = (
        PortSpec("hidden_states", ("B", "T", "D"), "floating"),
        PortSpec("weight", ("V", "D"), "floating"),
        PortSpec("labels", ("B", "T"), "int64"),
        PortSpec("loss_mask", ("B", "T"), "floating", optional=True),
    )
    output_ports = (
        PortSpec("loss", (), "floating"),
        PortSpec("ce_loss", (), "floating"),
        PortSpec("z_loss", (), "floating"),
        PortSpec("per_token_loss", ("B", "T"), "floating"),
        PortSpec("entropy_mean", (), "floating"),
        PortSpec("weight_mean", (), "floating"),
        PortSpec("num_errors", (), "floating", optional=True),
    )

    gamma: float
    ignore_index: int
    chunk_size: int
    detach_entropy: bool
    normalize_weights: bool

    def __init__(
        self, gamma: float = 1.0, ignore_index: int = -100, chunk_size: int = 1024,
        detach_entropy: bool = True, normalize_weights: bool = False,
    ) -> None:
        """Validate hyperparameters for checkpoint-tiled linear MiLe Loss."""
        super().__init__()
        _validate_mile_params(gamma, chunk_size, min_chunk=1)
        self.gamma = float(gamma)
        self.ignore_index = ignore_index
        self.chunk_size = chunk_size
        self.detach_entropy = bool(detach_entropy)
        self.normalize_weights = bool(normalize_weights)

    def _tile_sums(
        self, h_chunk: Tensor, weight: Tensor, y_chunk: Tensor, w_chunk: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Project one tile ``(C, D) -> (C, V)`` and reuse ``logsumexp`` for CE/H/z-loss."""
        # Step 1: project hidden tile to vocabulary logits and compute logsumexp once.
        logits_c = F.linear(h_chunk, weight).float()  # (C, V)
        lse = torch.logsumexp(logits_c, dim=-1)  # (C,)
        log_probs = logits_c - lse.unsqueeze(-1)  # (C, V)
        probs = log_probs.exp()  # (C, V)
        # Step 2: compute token entropy and MiLe difficulty weights (1 + H(p))^gamma.
        safe_lp = torch.where(probs > 0, log_probs, log_probs.new_zeros(()))  # (C, V)
        entropy_sum = (-(probs * safe_lp)).sum(dim=-1)  # (C,)
        entropy = entropy_sum.clamp_min(0.0)  # (C,)
        ent_for_w = entropy.detach() if self.detach_entropy else entropy  # (C,)
        weights = (1.0 + ent_for_w).pow(self.gamma)  # (C,)
        # Step 3: compute masked cross-entropy from shared logsumexp and target logits.
        safe_y = y_chunk.clamp(min=0)  # (C,)
        target_index = safe_y.unsqueeze(-1)  # (C, 1)
        target_logits = logits_c.gather(dim=-1, index=target_index).squeeze(-1)  # (C,)
        ce_raw = lse - target_logits  # (C,)
        safe_ce = torch.where(w_chunk > 0, ce_raw, ce_raw.new_zeros(()))  # (C,)
        ce_masked = safe_ce * w_chunk  # (C,)
        # Step 4: reduce MiLe, CE, z-loss, entropy, weights, and argmax error counts.
        mile_sum = (weights * ce_masked).sum()  # ()
        ce_sum = ce_masked.sum()  # ()
        z_masked = torch.where(w_chunk > 0, lse.pow(2) * w_chunk, lse.new_zeros(()))  # (C,)
        z_sum = z_masked.sum()  # ()
        ent_sum = (entropy.detach() * w_chunk).sum()  # ()
        w_sum = (weights * w_chunk).sum()  # ()
        preds = logits_c.detach().argmax(dim=-1)  # (C,)
        wrong_valid = (preds != y_chunk) & (w_chunk > 0)  # (C,)
        errs = wrong_valid.sum().float()  # ()
        return mile_sum, ce_sum, z_sum, ent_sum, w_sum, errs, ce_masked.detach()

    def _accumulate_tiles(
        self, flat_h: Tensor, weight: Tensor, flat_y: Tensor, flat_w: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, list[Tensor]]:
        """Run (optionally checkpointed) tiles and return fp32 sums plus per-token CE list."""
        mile_total = flat_h.new_zeros((), dtype=torch.float32)  # ()
        ce_total = flat_h.new_zeros((), dtype=torch.float32)  # ()
        z_total = flat_h.new_zeros((), dtype=torch.float32)  # ()
        ent_total = flat_h.new_zeros((), dtype=torch.float32)  # ()
        w_total = flat_h.new_zeros((), dtype=torch.float32)  # ()
        err_total = flat_h.new_zeros((), dtype=torch.float32)  # ()
        tok_chunks: list[Tensor] = []
        use_ckpt = (flat_h.requires_grad or weight.requires_grad) and torch.is_grad_enabled()
        num_tokens = flat_h.size(0)
        for start in range(0, num_tokens, self.chunk_size):
            end = min(start + self.chunk_size, num_tokens)
            h_c, y_c, w_c = flat_h[start:end], flat_y[start:end], flat_w[start:end]
            if use_ckpt:
                m_s, c_s, z_s, e_s, w_s, err_s, tok_c = checkpoint(
                    self._tile_sums, h_c, weight, y_c, w_c, use_reentrant=False
                )
            else:
                m_s, c_s, z_s, e_s, w_s, err_s, tok_c = self._tile_sums(h_c, weight, y_c, w_c)
            mile_total = mile_total + m_s  # ()
            ce_total = ce_total + c_s  # ()
            z_total = z_total + z_s  # ()
            ent_total = ent_total + e_s  # ()
            w_total = w_total + w_s  # ()
            err_total = err_total + err_s  # ()
            tok_chunks.append(tok_c)  # (C,)
        return mile_total, ce_total, z_total, ent_total, w_total, err_total, tok_chunks

    def forward(
        self, hidden_states: Tensor, weight: Tensor, labels: Tensor,
        loss_mask: Tensor | None = None, z_loss_coeff: float = 0.0,
    ) -> dict[str, Tensor | None]:
        """Return exact MiLe loss, unscaled CE, optional z-loss, entropy, weights, and errors."""
        # Step 1: flatten hidden states, labels, and combined ignore_index/loss_mask mask.
        batch_size, seq_len, dim = hidden_states.shape
        flat_h = hidden_states.reshape(-1, dim)  # (N, D)
        flat_y = labels.long().reshape(-1)  # (N,)
        valid = (labels != self.ignore_index).float()  # (B, T)
        if loss_mask is not None:
            valid = valid * loss_mask.to(device=valid.device, dtype=valid.dtype)  # (B, T)
        flat_w = valid.reshape(-1)  # (N,)
        valid_sum = flat_w.sum()  # ()
        denom = valid_sum.clamp_min(1.0)  # ()
        # Step 2: accumulate checkpoint-tiled MiLe, CE, entropy, z-loss, and error counts.
        m_tot, c_tot, z_tot, e_tot, w_tot, err_tot, tok_chunks = self._accumulate_tiles(
            flat_h, weight, flat_y, flat_w
        )
        # Step 3: reduce with optional weight normalization and unscaled CE diagnostics.
        if self.normalize_weights:
            loss = torch.where(valid_sum > 0, m_tot / w_tot.clamp_min(1e-8), m_tot * 0.0)  # ()
        else:
            loss = m_tot / denom  # ()
        z_mean = (
            (z_loss_coeff * z_tot / denom) if z_loss_coeff > 0.0 else loss.new_zeros(())
        )  # ()
        return {
            "loss": loss,
            "ce_loss": (c_tot / denom).detach(),
            "z_loss": z_mean,
            "per_token_loss": torch.cat(tok_chunks).view(batch_size, seq_len),
            "entropy_mean": (e_tot / denom).detach(),
            "weight_mean": (w_tot.detach() / denom),
            "num_errors": err_tot.detach(),
        }
