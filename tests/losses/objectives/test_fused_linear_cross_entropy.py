"""Unit tests verifying exact CE + z-loss and gradient parity for FusedLinearCrossEntropy."""

from __future__ import annotations

import pytest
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


def _reference_per_token(h: torch.Tensor, w: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Full-logits masked per-token CE, shape (B, T)."""
    b, t, _ = h.shape
    logits = F.linear(h, w).float()
    raw = F.cross_entropy(logits.view(-1, w.size(0)), labels.view(-1), ignore_index=-100,
                          reduction="none").view(b, t)
    return raw * (labels != -100).float()


def test_fused_linear_ce_per_token_loss_is_real_not_flat_mean() -> None:
    """per_token_loss must equal the true masked per-token CE (domain/position metrics read it)."""
    torch.manual_seed(3)
    b, t, d, v = 2, 11, 16, 64
    h, w = torch.randn(b, t, d), torch.randn(v, d)
    labels = torch.randint(0, v, (b, t))
    labels[0, 2] = -100
    out = FusedLinearCrossEntropy(chunk_size=4, prefer_cce=False)(h, w, labels)
    expected = _reference_per_token(h, w, labels)
    torch.testing.assert_close(out["per_token_loss"], expected, atol=1e-5, rtol=1e-5)
    assert out["per_token_loss"].std() > 0  # not the old flat ce_mean * valid placeholder


def test_fused_linear_ce_cce_path_matches_reference_and_reports_unknown_errors() -> None:
    """CCE path returns real per-token loss, exact z-loss, and num_errors=None."""
    torch.manual_seed(5)
    b, t, d, v = 2, 7, 16, 32
    h = torch.randn(b, t, d).bfloat16().float().requires_grad_(True)  # bf16-exact
    w = torch.randn(v, d).bfloat16().float().requires_grad_(True)
    labels = torch.randint(0, v, (b, t))
    labels[1, 0] = -100

    def fake_cce(e, c, y, ignore_index=-100, reduction="mean", return_lse=False):
        logits = F.linear(e.float(), c.float())
        lse = torch.logsumexp(logits, dim=-1)
        nll = F.cross_entropy(logits, y, ignore_index=ignore_index, reduction="none")
        return nll, lse

    crit = FusedLinearCrossEntropy(prefer_cce=True)
    out = crit._forward_cce(fake_cce, h, w, labels, z_loss_coeff=1e-4)
    assert out is not None and out["num_errors"] is None
    valid = (labels != -100).float()
    logits = F.linear(h, w).float()
    z_ref = 1e-4 * (torch.logsumexp(logits, dim=-1).pow(2) * valid).sum() / valid.sum()
    torch.testing.assert_close(out["per_token_loss"], _reference_per_token(h, w, labels).detach(),
                               atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out["z_loss"], z_ref, atol=1e-6, rtol=1e-5)
    (out["loss"] + out["z_loss"]).backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()


def test_fused_linear_ce_cce_disables_itself_when_lse_is_not_differentiable() -> None:
    """A CCE build whose lse has no grad must fall back loudly instead of dropping z-loss grads."""
    h = torch.randn(1, 4, 8, requires_grad=True)
    w = torch.randn(16, 8, requires_grad=True)
    labels = torch.randint(0, 16, (1, 4))

    def detached_lse_cce(e, c, y, ignore_index=-100, reduction="mean", return_lse=False):
        logits = F.linear(e, c).float()
        return F.cross_entropy(logits, y, reduction="none"), torch.logsumexp(logits, -1).detach()

    crit = FusedLinearCrossEntropy(prefer_cce=True)
    assert crit._forward_cce(detached_lse_cce, h, w, labels, z_loss_coeff=1e-4) is None
    assert crit._cce_disabled is True


def test_fused_linear_ce_falls_back_when_cce_lacks_return_lse() -> None:
    """CCE builds without ``return_lse`` keep the CCE path and rebuild exact lse for z-loss."""
    torch.manual_seed(7)
    h = torch.randn(2, 5, 8).bfloat16().float().requires_grad_(True)  # bf16-exact
    w = torch.randn(16, 8).bfloat16().float().requires_grad_(True)
    labels = torch.randint(0, 16, (2, 5))
    labels[0, 1] = -100

    def old_cce(e, c, y, ignore_index=-100, reduction="mean"):
        logits = F.linear(e.float(), c.float())
        return F.cross_entropy(logits, y, ignore_index=ignore_index, reduction=reduction)

    crit = FusedLinearCrossEntropy(prefer_cce=True)
    out = crit._forward_cce(old_cce, h, w, labels, z_loss_coeff=1e-3)
    assert out is not None and crit._cce_disabled is False and crit._cce_has_lse is False

    # Exact reference: tiled path computes CE and z-loss from the true logsumexp.
    h_ref = h.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    ref = FusedLinearCrossEntropy(prefer_cce=False)._forward_chunked(
        h_ref, w_ref, labels, None, 1e-3
    )
    torch.testing.assert_close(out["loss"], ref["loss"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out["z_loss"], ref["z_loss"], atol=1e-6, rtol=1e-5)
    (out["loss"] + out["z_loss"]).backward()
    (ref["loss"] + ref["z_loss"]).backward()
    torch.testing.assert_close(h.grad, h_ref.grad, atol=1e-3, rtol=1e-2)  # bf16 grad cast
    torch.testing.assert_close(w.grad, w_ref.grad, atol=1e-3, rtol=1e-2)

    # Without z-loss, the same old build is used directly (no return_lse requested).
    crit_no_z = FusedLinearCrossEntropy(prefer_cce=True)
    out_no_z = crit_no_z._forward_cce(old_cce, h, w, labels, z_loss_coeff=0.0)
    assert out_no_z is not None and crit_no_z._cce_has_lse is None
    assert float(out_no_z["z_loss"]) == 0.0


def test_fused_linear_ce_cce_reraises_unrelated_type_errors() -> None:
    """Only the missing ``return_lse`` signature triggers fallback; other TypeErrors surface."""
    h = torch.randn(1, 3, 8)
    w = torch.randn(16, 8)
    labels = torch.randint(0, 16, (1, 3))

    def broken_cce(e, c, y, ignore_index=-100, reduction="mean", return_lse=False):
        raise TypeError("bad tensor dtype")

    crit = FusedLinearCrossEntropy(prefer_cce=True)
    with pytest.raises(TypeError, match="bad tensor dtype"):
        crit._forward_cce(broken_cce, h, w, labels, z_loss_coeff=1e-5)


def test_fused_linear_ce_cce_receives_bf16_inputs_and_grads_reach_fp32_weight() -> None:
    """CCE's backward rejects fp32 embeddings, so fp32 inputs are cast to bf16 before the call."""
    torch.manual_seed(9)
    h = torch.randn(2, 4, 8, requires_grad=True)  # fp32 like final_norm output
    w = torch.randn(16, 8, requires_grad=True)  # fp32 master lm_head weight
    labels = torch.randint(0, 16, (2, 4))
    seen: list[torch.dtype] = []

    def strict_cce(e, c, y, ignore_index=-100, reduction="mean"):
        assert e.dtype in (torch.bfloat16, torch.float16), "Backwards requires bf16/fp16"
        assert c.dtype == e.dtype and e.is_contiguous()
        seen.append(e.dtype)
        logits = F.linear(e, c).float()
        return F.cross_entropy(logits, y, ignore_index=ignore_index, reduction=reduction)

    crit = FusedLinearCrossEntropy(prefer_cce=True)
    out = crit._forward_cce(strict_cce, h, w, labels, z_loss_coeff=1e-3)
    assert out is not None and seen == [torch.bfloat16]
    assert out["loss"].dtype == torch.float32
    (out["loss"] + out["z_loss"]).backward()
    assert w.grad is not None and w.grad.dtype == torch.float32 and torch.isfinite(w.grad).all()
    assert h.grad is not None and h.grad.dtype == torch.float32 and torch.isfinite(h.grad).all()
    ref = FusedLinearCrossEntropy(prefer_cce=False)._forward_chunked(
        h.detach(), w.detach(), labels, None, 1e-3
    )
    torch.testing.assert_close(out["loss"], ref["loss"], atol=5e-2, rtol=2e-2)
