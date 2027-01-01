"""Entropy-weighted MiLe Loss objective (arXiv:2310.19531v8) over vocabulary logits."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LOSSES


def _validate_mile_params(gamma: float, chunk_size: int, min_chunk: int = 0) -> None:
    """Validate finite non-negative ``gamma`` and non-bool integer ``chunk_size``."""
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)):
        raise ValueError(f"gamma must be a non-negative finite number (not bool), got {gamma!r}.")
    if not math.isfinite(float(gamma)) or float(gamma) < 0.0:
        raise ValueError(f"gamma must be finite and >= 0, got {gamma!r}.")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < min_chunk:
        raise ValueError(
            f"chunk_size must be an int >= {min_chunk} (not bool), got {chunk_size!r}."
        )


@LOSSES.register("mile_loss")
class MiLeLoss(nn.Module):
    """Causal LM MiLe Loss: ``(1 + H(p))^gamma * CE`` with optional detach and normalization."""

    input_ports = (
        PortSpec("logits", ("B", "T", "V"), "floating"),
        PortSpec("labels", ("B", "T"), "int64"),
        PortSpec("loss_mask", ("B", "T"), "floating", optional=True),
    )
    output_ports = (
        PortSpec("loss", (), "floating"),
        PortSpec("ce_loss", (), "floating"),
        PortSpec("per_token_loss", ("B", "T"), "floating"),
        PortSpec("entropy_mean", (), "floating"),
        PortSpec("weight_mean", (), "floating"),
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
        """Validate hyperparameters for MiLe entropy-weighted cross-entropy."""
        super().__init__()
        _validate_mile_params(gamma, chunk_size, min_chunk=0)
        self.gamma = float(gamma)
        self.ignore_index = ignore_index
        self.chunk_size = chunk_size
        self.detach_entropy = bool(detach_entropy)
        self.normalize_weights = bool(normalize_weights)

    def _tile_mile(
        self, logits_c: Tensor, y_c: Tensor, w_c: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Compute MiLe sum, CE sum, entropy sum, weight sum, and masked CE for one tile."""
        # Step 1: compute log-probabilities and probabilities in fp32.
        logits_fp32 = logits_c.float()  # (C, V)
        log_probs = F.log_softmax(logits_fp32, dim=-1)  # (C, V)
        probs = log_probs.exp()  # (C, V)
        # Step 2: compute token entropy; zero out log_probs where p == 0 to avoid 0 * -inf = NaN.
        zero_scalar = log_probs.new_zeros(())  # ()
        safe_lp = torch.where(probs > 0, log_probs, zero_scalar)  # (C, V)
        entropy_terms = -(probs * safe_lp)  # (C, V)
        entropy_sum = entropy_terms.sum(dim=-1)  # (C,)
        entropy = entropy_sum.clamp_min(0.0)  # (C,)
        # Step 3: turn entropy into difficulty weight (1 + H(p))^gamma.
        ent_for_w = entropy.detach() if self.detach_entropy else entropy  # (C,)
        weights = (1.0 + ent_for_w).pow(self.gamma)  # (C,)
        # Step 4: gather target cross-entropy and mask out ignored positions.
        safe_y = y_c.clamp(min=0)  # (C,)
        target_index = safe_y.unsqueeze(-1)  # (C, 1)
        target_lp = log_probs.gather(dim=-1, index=target_index)  # (C, 1)
        ce_raw = -target_lp.squeeze(-1)  # (C,)
        safe_ce = torch.where(w_c > 0, ce_raw, ce_raw.new_zeros(()))  # (C,)
        ce_masked = safe_ce * w_c  # (C,)
        # Step 5: reduce tile sums.
        mile_sum = (weights * ce_masked).sum()  # ()
        ce_sum = ce_masked.sum()  # ()
        ent_sum = (entropy.detach() * w_c).sum()  # ()
        w_sum = (weights * w_c).sum()  # ()
        return mile_sum, ce_sum, ent_sum, w_sum, ce_masked.detach()

    def _accumulate_tiles(
        self, flat_logits: Tensor, flat_y: Tensor, flat_w: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, list[Tensor]]:
        """Accumulate exact fp32 MiLe, CE, entropy, and weight sums over tiles."""
        num_tokens = flat_logits.size(0)
        step = self.chunk_size if self.chunk_size > 0 else max(num_tokens, 1)
        mile_total = flat_logits.new_zeros((), dtype=torch.float32)  # ()
        ce_total = flat_logits.new_zeros((), dtype=torch.float32)  # ()
        ent_total = flat_logits.new_zeros((), dtype=torch.float32)  # ()
        w_total = flat_logits.new_zeros((), dtype=torch.float32)  # ()
        tok_chunks: list[Tensor] = []
        for start in range(0, num_tokens, step):
            end = min(start + step, num_tokens)
            m_s, c_s, e_s, w_s, tok_c = self._tile_mile(
                flat_logits[start:end], flat_y[start:end], flat_w[start:end]
            )
            mile_total = mile_total + m_s  # ()
            ce_total = ce_total + c_s  # ()
            ent_total = ent_total + e_s  # ()
            w_total = w_total + w_s  # ()
            tok_chunks.append(tok_c)  # (C,)
        return mile_total, ce_total, ent_total, w_total, tok_chunks

    def forward(
        self, logits: Tensor, labels: Tensor, loss_mask: Tensor | None = None
    ) -> dict[str, Tensor]:
        """Return ``loss``, unscaled ``ce_loss``/``per_token_loss``, ``entropy_mean``,
        and ``weight_mean``.
        """
        # Step 1: flatten logits, labels, and combined ignore_index/loss_mask validity weights.
        batch_size, seq_len, vocab_size = logits.shape
        flat_logits = logits.reshape(-1, vocab_size)  # (N, V)
        flat_y = labels.long().reshape(-1)  # (N,)
        valid = (labels != self.ignore_index).float()  # (B, T)
        if loss_mask is not None:
            valid = valid * loss_mask.to(device=valid.device, dtype=valid.dtype)  # (B, T)
        flat_w = valid.reshape(-1)  # (N,)
        valid_sum = flat_w.sum()  # ()
        denom = valid_sum.clamp_min(1.0)  # ()
        # Step 2: accumulate exact MiLe and CE sums over fp32 tiles to cap peak VRAM.
        m_tot, c_tot, e_tot, w_tot, tok_chunks = self._accumulate_tiles(flat_logits, flat_y, flat_w)
        # Step 3: reduce with optional weight normalization while keeping CE metrics unscaled.
        if self.normalize_weights:
            loss = torch.where(valid_sum > 0, m_tot / w_tot.clamp_min(1e-8), m_tot * 0.0)  # ()
        else:
            loss = m_tot / denom  # ()
        return {
            "loss": loss,
            "ce_loss": (c_tot / denom).detach(),
            "per_token_loss": torch.cat(tok_chunks).view(batch_size, seq_len),  # (B, T)
            "entropy_mean": (e_tot / denom).detach(),
            "weight_mean": (w_tot.detach() / denom),
        }
