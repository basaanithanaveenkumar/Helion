"""Unit tests for MiLeLoss (arXiv:2310.19531v8) entropy-weighted cross-entropy."""

import math

import pytest
import torch
import torch.nn.functional as F

from helion.core.registry import LOSSES
from helion.losses.objectives.cross_entropy import CrossEntropyLoss
from helion.losses.objectives.mile_loss import MiLeLoss


def _manual_mile_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    gamma: float,
    *,
    ignore_index: int = -100,
    loss_mask: torch.Tensor | None = None,
    detach_entropy: bool = True,
    normalize_weights: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference PyTorch implementation of Eq. (6) MiLe Loss in float32."""
    logits_f = logits.float()
    log_probs = F.log_softmax(logits_f, dim=-1)
    probs = log_probs.exp()
    terms = torch.where(probs > 0.0, probs * log_probs, torch.zeros_like(probs))
    entropy = -terms.sum(dim=-1)
    if detach_entropy:
        entropy_for_w = entropy.detach()
    else:
        entropy_for_w = entropy
    weights = (1.0 + entropy_for_w).pow(gamma)
    ce_raw = F.cross_entropy(
        logits_f.reshape(-1, logits_f.size(-1)),
        labels.long().reshape(-1),
        ignore_index=ignore_index,
        reduction="none",
    ).view_as(labels)
    valid = (labels != ignore_index).float()
    if loss_mask is not None:
        valid = valid * loss_mask.float()
    valid_sum = valid.sum()
    if float(valid_sum.item()) == 0.0:
        zero = logits_f.sum() * 0.0
        return zero, zero, zero, zero
    ce_loss = (ce_raw * valid).sum() / valid_sum
    denom = (weights * valid).sum() if normalize_weights else valid_sum
    loss = (weights * ce_raw * valid).sum() / denom
    entropy_mean = (entropy * valid).sum() / valid_sum
    weight_mean = (weights * valid).sum() / valid_sum
    return loss, ce_loss, entropy_mean, weight_mean


def test_registry_and_ports() -> None:
    """Requirement: MiLeLoss is registered under 'mile_loss' with exact ports."""
    assert LOSSES.get("mile_loss") is MiLeLoss
    in_names = tuple(p.name for p in MiLeLoss.input_ports)
    out_names = tuple(p.name for p in MiLeLoss.output_ports)
    assert in_names == ("logits", "labels", "loss_mask")
    assert [p.optional for p in MiLeLoss.input_ports] == [False, False, True]
    assert out_names == ("loss", "ce_loss", "per_token_loss", "entropy_mean", "weight_mean")


@pytest.mark.parametrize(
    "bad_gamma", [-0.1, -1.0, float("nan"), float("inf"), float("-inf"), True, False]
)
def test_init_rejects_invalid_gamma(bad_gamma: object) -> None:
    """Requirement: gamma < 0, non-finite, or bool is rejected."""
    with pytest.raises((ValueError, TypeError)):
        MiLeLoss(gamma=bad_gamma)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_chunk", [-1, -16, True, False])
def test_init_rejects_invalid_chunk_size(bad_chunk: object) -> None:
    """Requirement: chunk_size < 0 or bool is rejected."""
    with pytest.raises((ValueError, TypeError)):
        MiLeLoss(chunk_size=bad_chunk)  # type: ignore[arg-type]


def test_hand_worked_two_token_exact_eq6() -> None:
    """Requirement: Exact numerical match to Eq. (6) on a 2-token worked example."""
    gamma = 1.5
    logits = torch.tensor([[[0.0, 0.0], [2.0, 0.0]]], dtype=torch.float32)
    labels = torch.tensor([[0, 1]], dtype=torch.long)

    out = MiLeLoss(gamma=gamma, chunk_size=0)(logits, labels)

    # Token 0: p = [0.5, 0.5], H0 = ln(2), CE0 = ln(2).
    h0 = math.log(2.0)
    ce0 = math.log(2.0)
    w0 = (1.0 + h0) ** gamma

    # Token 1: p = [e^2 / (e^2 + 1), 1 / (e^2 + 1)], label = 1.
    e2 = math.exp(2.0)
    p1_0 = e2 / (e2 + 1.0)
    p1_1 = 1.0 / (e2 + 1.0)
    h1 = -(p1_0 * math.log(p1_0) + p1_1 * math.log(p1_1))
    ce1 = -math.log(p1_1)
    w1 = (1.0 + h1) ** gamma

    expected_loss = 0.5 * (w0 * ce0 + w1 * ce1)
    expected_ce = 0.5 * (ce0 + ce1)
    expected_h = 0.5 * (h0 + h1)
    expected_w = 0.5 * (w0 + w1)

    assert out["loss"].item() == pytest.approx(expected_loss, abs=1e-6)
    assert out["ce_loss"].item() == pytest.approx(expected_ce, abs=1e-6)
    assert out["entropy_mean"].item() == pytest.approx(expected_h, abs=1e-6)
    assert out["weight_mean"].item() == pytest.approx(expected_w, abs=1e-6)
    assert torch.allclose(
        out["per_token_loss"], torch.tensor([[ce0, ce1]], dtype=torch.float32), atol=1e-6
    )


def test_gamma_zero_matches_cross_entropy_and_gradients() -> None:
    """Requirement: gamma=0.0 matches CrossEntropyLoss within 1e-6 and weight_mean == 1.0."""
    torch.manual_seed(13)
    logits_a = torch.randn(2, 5, 11, requires_grad=True)
    logits_b = logits_a.detach().clone().requires_grad_(True)
    labels = torch.randint(0, 11, (2, 5))
    mask = torch.tensor([[1.0, 1.0, 0.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0, 1.0]])

    mile_out = MiLeLoss(gamma=0.0, chunk_size=0)(logits_a, labels, loss_mask=mask)
    ce_out = CrossEntropyLoss(chunk_size=0)(logits_b, labels, loss_mask=mask)

    assert mile_out["loss"].item() == pytest.approx(ce_out["loss"].item(), abs=1e-6)
    assert mile_out["ce_loss"].item() == pytest.approx(ce_out["loss"].item(), abs=1e-6)
    assert mile_out["weight_mean"].item() == pytest.approx(1.0, abs=1e-6)
    assert torch.allclose(mile_out["per_token_loss"], ce_out["per_token_loss"], atol=1e-6)

    mile_out["loss"].backward()
    ce_out["loss"].backward()
    assert logits_a.grad is not None and logits_b.grad is not None
    assert torch.allclose(logits_a.grad, logits_b.grad, atol=1e-6)


def test_higher_entropy_token_gets_larger_weight_and_per_token_loss_is_unscaled() -> None:
    """Requirement: Higher-entropy token gets strictly larger weight; per_token_loss is CE."""
    # High-entropy token (uniform) vs low-entropy token (peaked).
    logits_hi = torch.tensor([[[0.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)
    logits_lo = torch.tensor([[[8.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)
    labels = torch.tensor([[0]], dtype=torch.long)
    loss_fn = MiLeLoss(gamma=1.0, chunk_size=0)

    out_hi = loss_fn(logits_hi, labels)
    out_lo = loss_fn(logits_lo, labels)
    assert out_hi["weight_mean"].item() > out_lo["weight_mean"].item()

    # Combined batch: verify per_token_loss stays unscaled masked CE.
    both_logits = torch.cat([logits_hi, logits_lo], dim=1)
    both_labels = torch.tensor([[0, 0]], dtype=torch.long)
    mask = torch.tensor([[1.0, 1.0]])
    out_both = loss_fn(both_logits, both_labels, loss_mask=mask)
    expected_ce = out_both["per_token_loss"].sum() / mask.sum()
    assert out_both["ce_loss"].item() == pytest.approx(expected_ce.item(), abs=1e-6)
    assert out_both["loss"].item() > out_both["ce_loss"].item()


@pytest.mark.parametrize("detach_entropy", [True, False])
def test_detach_entropy_gradients_match_manual_reference(detach_entropy: bool) -> None:
    """Requirement: Both detach_entropy=True and False match manual autograd reference."""
    torch.manual_seed(29)
    logits_m = torch.randn(2, 4, 9, requires_grad=True)
    logits_r = logits_m.detach().clone().requires_grad_(True)
    labels = torch.randint(0, 9, (2, 4))

    out = MiLeLoss(gamma=1.25, detach_entropy=detach_entropy, chunk_size=0)(logits_m, labels)
    ref_loss, ref_ce, ref_h, ref_w = _manual_mile_loss(
        logits_r, labels, gamma=1.25, detach_entropy=detach_entropy
    )
    out["loss"].backward()
    ref_loss.backward()

    assert out["loss"].item() == pytest.approx(ref_loss.item(), abs=1e-6)
    assert out["ce_loss"].item() == pytest.approx(ref_ce.item(), abs=1e-6)
    assert out["entropy_mean"].item() == pytest.approx(ref_h.item(), abs=1e-6)
    assert out["weight_mean"].item() == pytest.approx(ref_w.item(), abs=1e-6)
    assert logits_m.grad is not None and logits_r.grad is not None
    assert torch.allclose(logits_m.grad, logits_r.grad, atol=1e-6)


def test_detach_entropy_true_vs_false_gradients_differ() -> None:
    """Requirement: detach_entropy=False produces different gradients than True."""
    torch.manual_seed(37)
    base = torch.randn(2, 4, 7)
    labels = torch.randint(0, 7, (2, 4))

    l_det = base.clone().requires_grad_(True)
    l_att = base.clone().requires_grad_(True)
    MiLeLoss(gamma=1.0, detach_entropy=True, chunk_size=0)(l_det, labels)["loss"].backward()
    MiLeLoss(gamma=1.0, detach_entropy=False, chunk_size=0)(l_att, labels)["loss"].backward()

    assert l_det.grad is not None and l_att.grad is not None
    assert not torch.allclose(l_det.grad, l_att.grad, atol=1e-5)


def test_normalize_weights_true_vs_false() -> None:
    """Requirement: normalize_weights=True divides by sum(m*w) while weight_mean is unnormalized."""
    torch.manual_seed(41)
    logits = torch.randn(2, 4, 8)
    labels = torch.randint(0, 8, (2, 4))
    mask = torch.tensor([[1.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0]])

    out_norm = MiLeLoss(gamma=1.5, normalize_weights=True, chunk_size=0)(
        logits, labels, loss_mask=mask
    )
    out_raw = MiLeLoss(gamma=1.5, normalize_weights=False, chunk_size=0)(
        logits, labels, loss_mask=mask
    )
    ref_norm, _, _, ref_w = _manual_mile_loss(
        logits, labels, gamma=1.5, loss_mask=mask, normalize_weights=True
    )

    assert out_norm["loss"].item() == pytest.approx(ref_norm.item(), abs=1e-6)
    assert out_norm["weight_mean"].item() == pytest.approx(ref_w.item(), abs=1e-6)
    assert out_norm["weight_mean"].item() == pytest.approx(
        out_raw["weight_mean"].item(), abs=1e-6
    )
    assert out_norm["loss"].item() != pytest.approx(out_raw["loss"].item(), abs=1e-4)


def test_chunked_vs_unchunked_forward_and_backward_parity() -> None:
    """Requirement: chunk_size=2 matches chunk_size=0 for forward and backward."""
    torch.manual_seed(53)
    base = torch.randn(2, 5, 13)
    labels = torch.randint(0, 13, (2, 5))
    mask = torch.tensor([[1.0, 1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0, 1.0]])

    l_chunk = base.clone().requires_grad_(True)
    l_full = base.clone().requires_grad_(True)
    out_chunk = MiLeLoss(gamma=1.2, chunk_size=2, detach_entropy=False)(
        l_chunk, labels, loss_mask=mask
    )
    out_full = MiLeLoss(gamma=1.2, chunk_size=0, detach_entropy=False)(
        l_full, labels, loss_mask=mask
    )

    for key in ("loss", "ce_loss", "entropy_mean", "weight_mean"):
        assert out_chunk[key].item() == pytest.approx(out_full[key].item(), abs=1e-6)
    assert torch.allclose(out_chunk["per_token_loss"], out_full["per_token_loss"], atol=1e-6)

    out_chunk["loss"].backward()
    out_full["loss"].backward()
    assert l_chunk.grad is not None and l_full.grad is not None
    assert torch.allclose(l_chunk.grad, l_full.grad, atol=1e-6)


def test_ignore_index_all_masked_and_neg_inf_logits() -> None:
    """Requirement: ignore_index, all-masked batch, and -inf logits stay finite with no NaN."""
    # All-masked batch via ignore_index and via zero loss_mask.
    logits = torch.randn(2, 3, 6, requires_grad=True)
    all_ignored = torch.full((2, 3), -100, dtype=torch.long)
    out_ign = MiLeLoss(gamma=1.0, chunk_size=2)(logits, all_ignored)
    for key in ("loss", "ce_loss", "entropy_mean", "weight_mean"):
        assert out_ign[key].item() == 0.0
        assert torch.isfinite(out_ign[key])
    assert torch.equal(out_ign["per_token_loss"], torch.zeros(2, 3))
    out_ign["loss"].backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # -inf masked logits: 0 * -inf must not produce NaN.
    logits_inf = torch.tensor([[[1.0, float("-inf"), 0.5, float("-inf")]]], dtype=torch.float32)
    labels_inf = torch.tensor([[0]], dtype=torch.long)
    out_inf = MiLeLoss(gamma=1.0, chunk_size=0)(logits_inf, labels_inf)
    for key in ("loss", "ce_loss", "entropy_mean", "weight_mean"):
        assert torch.isfinite(out_inf[key])
    assert not torch.isnan(out_inf["per_token_loss"]).any()
