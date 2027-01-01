"""Memory-efficient linear cross-entropy + fused z-loss without full (B, T, V) logits."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LOSSES

_CCE_DTYPES = (torch.bfloat16, torch.float16)


def _try_import_cce() -> Callable[..., Any] | None:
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
    ``per_token_loss`` is always the real masked per-token CE; ``num_errors`` is ``None`` when the
    backend cannot know it (CCE never materialises logits).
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
        PortSpec("num_errors", (), "floating", optional=True),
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
        self._cce_disabled = False
        self._cce_has_lse: bool | None = None  # None = untested, False = rebuild lse from nll

    def _tile_sums(
        self, h_chunk: Tensor, weight: Tensor, y_chunk: Tensor, w_chunk: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return exact CE sum, z-loss sum (lse^2), error count and per-token CE for one tile."""
        # Step 1: project only this token tile (C, D) @ (D, V) -> (C, V) in fp32.
        logits_c = F.linear(h_chunk, weight).float()  # (C, V)
        # Step 2: compute logsumexp once and reuse for both CE and z-loss.
        lse = torch.logsumexp(logits_c, dim=-1)  # (C,)
        safe_y = y_chunk.clamp(min=0)  # (C,)
        target_index = safe_y.unsqueeze(-1)  # (C, 1)
        target_logits = logits_c.gather(dim=-1, index=target_index).squeeze(-1)  # (C,)
        ce_tok = (lse - target_logits) * w_chunk  # (C,)
        z_tok = lse.pow(2) * w_chunk  # (C,)
        # Step 3: count argmax prediction errors on valid tokens only.
        preds = logits_c.detach().argmax(dim=-1)  # (C,)
        wrong_valid = (preds != y_chunk) & (w_chunk > 0)  # (C,)
        errs = wrong_valid.sum().float()  # ()
        return ce_tok.sum(), z_tok.sum(), errs, ce_tok.detach()

    def _forward_chunked(
        self,
        hidden_states: Tensor,
        weight: Tensor,
        labels: Tensor,
        loss_mask: Tensor | None,
        z_loss_coeff: float,
    ) -> dict[str, Tensor | None]:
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
        tok_chunks: list[Tensor] = []
        use_ckpt = (hidden_states.requires_grad or weight.requires_grad) and torch.is_grad_enabled()
        num_tokens = flat_h.size(0)

        for start in range(0, num_tokens, self.chunk_size):
            end = min(start + self.chunk_size, num_tokens)
            h_c, y_c, w_c = flat_h[start:end], flat_y[start:end], flat_w[start:end]
            if use_ckpt:
                ce_s, z_s, err_s, tok_c = checkpoint(
                    self._tile_sums, h_c, weight, y_c, w_c, use_reentrant=False
                )
            else:
                ce_s, z_s, err_s, tok_c = self._tile_sums(h_c, weight, y_c, w_c)
            ce_total = ce_total + ce_s  # ()
            z_total = z_total + z_s  # ()
            err_total = err_total + err_s  # ()
            tok_chunks.append(tok_c)  # (C,)

        ce_mean = ce_total / denom  # ()
        z_mean = (z_loss_coeff * z_total / denom) if z_loss_coeff > 0.0 else ce_mean.new_zeros(())
        per_tok = torch.cat(tok_chunks).view(batch_size, seq_len)  # (B, T) real masked CE
        return {
            "loss": ce_mean,
            "z_loss": z_mean,
            "per_token_loss": per_tok,
            "num_errors": err_total.detach(),
        }

    @staticmethod
    def _cce_inputs(hidden_states: Tensor, weight: Tensor) -> tuple[Tensor, Tensor]:
        """Cast fp32 hidden states / head weight to bf16 (CCE backward only supports bf16/fp16)."""
        low = hidden_states.dtype if hidden_states.dtype in _CCE_DTYPES else torch.bfloat16
        # Differentiable casts: grads flow back to the fp32 master head weight unchanged.
        return hidden_states.to(low), weight.to(low)

    def _target_logits(self, hidden_states: Tensor, weight: Tensor, labels: Tensor) -> Tensor:
        """Return the exact target logit ``h_t . W[y_t]`` per token in float32 (no full logits)."""
        dim = hidden_states.shape[-1]
        flat_h = hidden_states.reshape(-1, dim).float()  # (N, D)
        safe_y = labels.long().reshape(-1).clamp(min=0)  # (N,)
        w_rows = weight[safe_y].float()  # (N, D) gathered head rows
        return (flat_h * w_rows).sum(dim=-1).view(labels.shape)  # (B, T)

    def _call_cce(
        self, cce_fn: Callable[..., Any], hidden_states: Tensor, weight: Tensor, labels: Tensor,
        want_lse: bool,
    ) -> tuple[Tensor, Tensor | None]:
        """Call CCE for per-token NLL; request ``return_lse`` only when supported and needed."""
        dim = hidden_states.shape[-1]
        # CCE asserts a contiguous (N, D) embedding matrix.
        args = (hidden_states.reshape(-1, dim).contiguous(), weight, labels.long().reshape(-1))
        kwargs: dict[str, Any] = {"ignore_index": self.ignore_index, "reduction": "none"}
        if want_lse and self._cce_has_lse is not False:
            try:
                nll, lse = cce_fn(*args, **kwargs, return_lse=True)
                self._cce_has_lse = True
                return nll, lse
            except TypeError as exc:
                if "return_lse" not in str(exc):
                    raise
                # cut-cross-entropy <= 25.1.1 has no return_lse; rebuild lse = nll + target logit.
                logger.info(
                    "cut-cross-entropy has no return_lse; reconstructing lse = nll + target "
                    "logit so z-loss keeps the fast CCE kernel."
                )
                self._cce_has_lse = False
        return cce_fn(*args, **kwargs), None

    def _forward_cce(
        self,
        cce_fn: Callable[..., Any],
        hidden_states: Tensor,
        weight: Tensor,
        labels: Tensor,
        z_loss_coeff: float,
    ) -> dict[str, Tensor | None] | None:
        """Run cut-cross-entropy; return ``None`` (and disable it) if z-loss grads would be lost."""
        batch_size, seq_len, _ = hidden_states.shape
        valid = (labels != self.ignore_index).float()  # (B, T)
        # Step 1: per-token NLL (and LSE when z-loss needs it) from the SRAM kernel.
        want_lse = z_loss_coeff > 0.0
        hidden_states, weight = self._cce_inputs(hidden_states, weight)  # bf16 / fp16
        raw_nll, lse = self._call_cce(cce_fn, hidden_states, weight, labels, want_lse)
        raw_nll = raw_nll.float().view(batch_size, seq_len)  # (B, T)
        if want_lse and lse is None:
            # Exact identity: nll = lse - z_y  =>  lse = nll + z_y (gradients flow through both).
            lse = raw_nll + self._target_logits(hidden_states, weight, labels)  # (B, T)
        nll = raw_nll * valid  # (B, T)
        if lse is not None:
            lse = lse.float().view(batch_size, seq_len)  # (B, T)
        if (
            lse is not None
            and z_loss_coeff > 0.0
            and hidden_states.requires_grad
            and not lse.requires_grad
        ):
            logger.warning(
                "cut-cross-entropy returned a non-differentiable lse; using the exact tiled "
                "path so z-loss gradients are not silently dropped."
            )
            self._cce_disabled = True
            return None
        # Step 2: reduce with the same valid-token denominator as the reference loss.
        denom = valid.sum().clamp_min(1.0)  # ()
        ce_mean = nll.sum() / denom  # ()
        z_mean = (
            z_loss_coeff * (lse.pow(2) * valid).sum() / denom
            if z_loss_coeff > 0.0 and lse is not None
            else ce_mean.new_zeros(())
        )  # ()
        return {
            "loss": ce_mean,
            "z_loss": z_mean,
            "per_token_loss": nll.detach(),
            "num_errors": None,  # CCE never materialises logits, so argmax errors are unknown
        }

    def forward(
        self,
        hidden_states: Tensor,
        weight: Tensor,
        labels: Tensor,
        loss_mask: Tensor | None = None,
        z_loss_coeff: float = 0.0,
    ) -> dict[str, Tensor | None]:
        """Compute exact CE and optional fused z-loss from hidden states and head weight."""
        use_cce = self.prefer_cce and not self._cce_disabled and hidden_states.is_cuda
        cce_fn = _try_import_cce() if use_cce else None
        if cce_fn is not None and loss_mask is None:
            result = self._forward_cce(cce_fn, hidden_states, weight, labels, z_loss_coeff)
            if result is not None:
                return result
        return self._forward_chunked(hidden_states, weight, labels, loss_mask, z_loss_coeff)
