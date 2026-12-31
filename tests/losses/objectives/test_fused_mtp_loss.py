"""Unit tests for FusedMtpLoss (Section 10 blind spec verification)."""

import math

import pytest
import torch
import torch.nn.functional as F

from helion.core.registry import LOSSES
from helion.losses.objectives.fused_mtp_loss import FusedMtpLoss


def test_registered_in_losses() -> None:
    """Req 3: FusedMtpLoss is registered in LOSSES under 'fused_mtp_loss'."""
    assert LOSSES.get("fused_mtp_loss") is FusedMtpLoss


def test_fused_matches_unfused_values_and_gradients() -> None:
    """Req 3: use_fused=True matches use_fused=False within 1e-5 for values and gradients."""
    torch.manual_seed(17)
    loss_fn = FusedMtpLoss(ignore_index=-100, chunk_size=4, prefer_cce=False)
    labels = torch.randint(0, 29, (2, 10))
    labels[0, -1] = -100
    mask = torch.ones((2, 10), dtype=torch.float32)
    mask[1, 0] = 0.0

    w_fused = torch.randn(29, 16, requires_grad=True)
    w_ref = w_fused.detach().clone().requires_grad_(True)
    h_fused = {
        2: torch.randn(2, 10, 16, requires_grad=True),
        3: torch.randn(2, 10, 16, requires_grad=True),
    }
    h_ref = {k: v.detach().clone().requires_grad_(True) for k, v in h_fused.items()}

    out_fused = loss_fn(h_fused, w_fused, labels, loss_mask=mask, coeff=0.3, use_fused=True)
    out_ref = loss_fn(h_ref, w_ref, labels, loss_mask=mask, coeff=0.3, use_fused=False)

    torch.testing.assert_close(out_fused["loss"], out_ref["loss"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_fused["raw_loss"], out_ref["raw_loss"], atol=1e-5, rtol=1e-5)
    for k in (2, 3):
        torch.testing.assert_close(
            out_fused["per_offset_loss"][k], out_ref["per_offset_loss"][k], atol=1e-5, rtol=1e-5
        )

    out_fused["loss"].backward()
    out_ref["loss"].backward()
    assert w_fused.grad is not None and w_ref.grad is not None
    torch.testing.assert_close(w_fused.grad, w_ref.grad, atol=1e-5, rtol=1e-5)
    for k in (2, 3):
        assert h_fused[k].grad is not None and h_ref[k].grad is not None
        torch.testing.assert_close(h_fused[k].grad, h_ref[k].grad, atol=1e-5, rtol=1e-5)


def test_coeff_scaling_and_unscaled_per_offset_reporting() -> None:
    """Req 3: loss == raw_loss * coeff while per_offset_loss stays unscaled."""
    torch.manual_seed(19)
    loss_fn = FusedMtpLoss(chunk_size=4, prefer_cce=False)
    h = {2: torch.randn(2, 6, 12), 3: torch.randn(2, 6, 12)}
    w = torch.randn(23, 12)
    labels = torch.randint(0, 23, (2, 6))

    out = loss_fn(h, w, labels, coeff=0.3, use_fused=False)
    mean_per_offset = 0.5 * (out["per_offset_loss"][2] + out["per_offset_loss"][3])
    torch.testing.assert_close(out["raw_loss"], mean_per_offset, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out["loss"], out["raw_loss"] * 0.3, atol=1e-6, rtol=1e-6)


def test_causal_offset_alignment_with_mask_and_ignore_index() -> None:
    """Req 3: Offset 2 aligns h[:, :T-1] with labels[:, 1:]; offset 3 aligns with [:, 2:]."""
    torch.manual_seed(23)
    loss_fn = FusedMtpLoss(ignore_index=-100, chunk_size=4, prefer_cce=False)
    h2 = torch.randn(2, 6, 8)
    h3 = torch.randn(2, 6, 8)
    w = torch.randn(17, 8)
    labels = torch.randint(0, 17, (2, 6))
    labels[0, 2] = -100
    mask = torch.tensor(
        [[1.0, 1.0, 1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0, 1.0, 0.0]], dtype=torch.float32
    )

    out = loss_fn({2: h2, 3: h3}, w, labels, loss_mask=mask, coeff=1.0, use_fused=False)

    for offset, hidden in ((2, h2), (3, h3)):
        shift = offset - 1
        logits = F.linear(hidden[:, :-shift, :], w)
        tgt = labels[:, shift:]
        per_tok = F.cross_entropy(
            logits.reshape(-1, 17), tgt.reshape(-1), ignore_index=-100, reduction="none"
        )
        valid = (tgt.reshape(-1) != -100).float() * mask[:, shift:].reshape(-1)
        expected = (per_tok * valid).sum() / valid.sum().clamp_min(1.0)
        torch.testing.assert_close(out["per_offset_loss"][offset], expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("bad_coeff", [-0.1, math.nan, math.inf])
def test_validation_rejects_bad_coeff(bad_coeff: float) -> None:
    """Req 3: Negative, NaN, or infinite coeff raises ValueError."""
    loss_fn = FusedMtpLoss()
    h = {2: torch.randn(1, 4, 8)}
    with pytest.raises(ValueError):
        loss_fn(h, torch.randn(11, 8), torch.randint(0, 11, (1, 4)), coeff=bad_coeff)


def test_validation_rejects_empty_dict_or_all_out_of_range_offsets() -> None:
    """Req 3: Empty mtp_hidden_states or all offsets with shift >= seq_len raise ValueError."""
    loss_fn = FusedMtpLoss()
    w = torch.randn(11, 8)
    labels = torch.randint(0, 11, (1, 3))
    with pytest.raises(ValueError):
        loss_fn({}, w, labels)
    with pytest.raises(ValueError):
        loss_fn({4: torch.randn(1, 3, 8), 5: torch.randn(1, 3, 8)}, w, labels)
