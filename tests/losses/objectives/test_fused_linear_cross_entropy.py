"""Unit tests verifying exact CE + z-loss and gradient parity for FusedLinearCrossEntropy."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from helion.core.registry import LOSSES
from helion.losses.objectives.fused_linear_cross_entropy import FusedLinearCrossEntropy


def test_fused_linear_ce_registered() -> None:
    """Registered in LOSSES under 'fused_linear_cross_entropy'."""
    assert "fused_linear_cross_entropy" in LOSSES
    assert LOSSES.get("fused_linear_cross_entropy") is FusedLinearCrossEntropy


def test_fused_linear_ce_matches_full_logits_forward_and_backward() -> None:
    """Tiled CE + fused z-loss matches full-logits loss and gradients to fp32 tolerance."""
    torch.manual_seed(42)
    b, t, d, v = 2, 17, 32, 128
    z_coeff = 1e-4

    h_ref = torch.randn(b, t, d, requires_grad=True)
    w_ref = torch.randn(v, d, requires_grad=True)
    labels = torch.randint(0, v, (b, t))
    labels[0, 3] = -100
    labels[1, 10] = -100
    valid = (labels != -100).float()

    # Reference full-logits CE + z-loss.
    logits = F.linear(h_ref, w_ref).float()
    ce_ref = F.cross_entropy(logits.view(-1, v), labels.view(-1), ignore_index=-100)
    lse_ref = torch.logsumexp(logits, dim=-1)
    z_ref = z_coeff * (lse_ref.pow(2) * valid).sum() / valid.sum().clamp_min(1.0)
    (ce_ref + z_ref).backward()

    # Tiled linear CE + fused z-loss (chunk_size=7 forces uneven final tile).
    h_fused = h_ref.detach().clone().requires_grad_(True)
    w_fused = w_ref.detach().clone().requires_grad_(True)
    criterion = FusedLinearCrossEntropy(chunk_size=7, prefer_cce=False)
    out = criterion(h_fused, w_fused, labels, z_loss_coeff=z_coeff)
    (out["loss"] + out["z_loss"]).backward()

    torch.testing.assert_close(out["loss"], ce_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out["z_loss"], z_ref, atol=1e-6, rtol=1e-5)
    assert h_fused.grad is not None and w_fused.grad is not None
    torch.testing.assert_close(h_fused.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w_fused.grad, w_ref.grad, atol=1e-5, rtol=1e-5)
    expected_err = ((logits.detach().argmax(dim=-1) != labels) & (valid > 0)).sum().float()
    torch.testing.assert_close(out["num_errors"], expected_err)


def test_fused_linear_ce_respects_custom_loss_mask() -> None:
    """Custom float loss_mask weights both CE and z-loss identically to reference."""
    torch.manual_seed(7)
    b, t, d, v = 2, 8, 16, 64
    z_coeff = 2e-4
    h = torch.randn(b, t, d, requires_grad=True)
    w = torch.randn(v, d, requires_grad=True)
    labels = torch.randint(0, v, (b, t))
    mask = torch.randint(0, 2, (b, t)).float()

    logits = F.linear(h, w).float()
    raw_ce = F.cross_entropy(logits.view(-1, v), labels.view(-1), reduction="none").view(b, t)
    denom = mask.sum().clamp_min(1.0)
    ce_ref = (raw_ce * mask).sum() / denom
    z_ref = z_coeff * (torch.logsumexp(logits, dim=-1).pow(2) * mask).sum() / denom

    criterion = FusedLinearCrossEntropy(chunk_size=5, prefer_cce=False)
    out = criterion(h, w, labels, loss_mask=mask, z_loss_coeff=z_coeff)
    torch.testing.assert_close(out["loss"], ce_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out["z_loss"], z_ref, atol=1e-6, rtol=1e-5)
