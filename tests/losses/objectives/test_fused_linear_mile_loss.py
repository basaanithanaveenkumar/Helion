"""Unit tests for FusedLinearMiLeLoss checkpoint-tiled linear MiLe + z-loss."""

import pytest
import torch

from helion.core.registry import LOSSES
from helion.losses.objectives.fused_linear_mile_loss import FusedLinearMiLeLoss
from helion.losses.objectives.mile_loss import MiLeLoss
from helion.losses.regularizers.z_loss import ZLoss


def test_registry_and_ports() -> None:
    """Requirement: FusedLinearMiLeLoss is registered with exact input and output ports."""
    assert LOSSES.get("fused_linear_mile_loss") is FusedLinearMiLeLoss
    in_names = tuple(p.name for p in FusedLinearMiLeLoss.input_ports)
    out_names = tuple(p.name for p in FusedLinearMiLeLoss.output_ports)
    assert in_names == ("hidden_states", "weight", "labels", "loss_mask")
    assert out_names == (
        "loss",
        "ce_loss",
        "z_loss",
        "per_token_loss",
        "entropy_mean",
        "weight_mean",
        "num_errors",
    )


@pytest.mark.parametrize("bad_chunk", [0, -1, -8, True, False])
def test_init_rejects_invalid_chunk_size(bad_chunk: object) -> None:
    """Requirement: chunk_size < 1 or bool is rejected."""
    with pytest.raises((ValueError, TypeError)):
        FusedLinearMiLeLoss(chunk_size=bad_chunk)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_gamma", [-0.1, -2.0, float("nan"), float("inf"), float("-inf"), True, False]
)
def test_init_rejects_invalid_gamma(bad_gamma: object) -> None:
    """Requirement: gamma < 0, non-finite, or bool is rejected."""
    with pytest.raises((ValueError, TypeError)):
        FusedLinearMiLeLoss(gamma=bad_gamma)  # type: ignore[arg-type]


@pytest.mark.parametrize("detach_entropy", [True, False])
@pytest.mark.parametrize("normalize_weights", [True, False])
@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0, 2.0])
def test_forward_and_backward_parity_with_mile_and_z_loss(
    detach_entropy: bool,
    normalize_weights: bool,
    gamma: float,
) -> None:
    """Requirement: Exact forward + backward parity against MiLeLoss + ZLoss."""
    torch.manual_seed(101)
    bsz, seq_len, dim, vocab = 2, 5, 8, 17
    h_base = torch.randn(bsz, seq_len, dim)
    w_base = torch.randn(vocab, dim)
    labels = torch.randint(0, vocab, (bsz, seq_len))
    labels[0, 1] = -100
    labels[1, 4] = -100
    loss_mask = torch.ones(bsz, seq_len)
    loss_mask[0, 3] = 0.0
    z_coeff = 0.1

    h_fused = h_base.clone().requires_grad_(True)
    w_fused = w_base.clone().requires_grad_(True)
    fused_fn = FusedLinearMiLeLoss(
        gamma=gamma,
        chunk_size=3,
        detach_entropy=detach_entropy,
        normalize_weights=normalize_weights,
    )
    f_out = fused_fn(
        h_fused, w_fused, labels, loss_mask=loss_mask, z_loss_coeff=z_coeff
    )
    (f_out["loss"] + f_out["z_loss"]).backward()

    h_ref = h_base.clone().requires_grad_(True)
    w_ref = w_base.clone().requires_grad_(True)
    logits_ref = h_ref @ w_ref.t()
    mile_ref = MiLeLoss(
        gamma=gamma,
        chunk_size=0,
        detach_entropy=detach_entropy,
        normalize_weights=normalize_weights,
    )(logits_ref, labels, loss_mask=loss_mask)
    z_ref = ZLoss(coeff=z_coeff, chunk_size=0)(
        logits_ref, labels=labels, loss_mask=loss_mask
    )["loss"]
    (mile_ref["loss"] + z_ref).backward()

    valid = (labels != -100).float() * loss_mask
    expected_errors = ((logits_ref.detach().argmax(dim=-1) != labels) & (valid > 0)).sum().float()

    tol = {"atol": 1e-5, "rtol": 1e-5}
    assert torch.allclose(f_out["loss"], mile_ref["loss"], **tol)
    assert torch.allclose(f_out["ce_loss"], mile_ref["ce_loss"], **tol)
    assert torch.allclose(f_out["z_loss"], z_ref, **tol)
    assert torch.allclose(f_out["per_token_loss"], mile_ref["per_token_loss"], **tol)
    assert torch.allclose(f_out["entropy_mean"], mile_ref["entropy_mean"], **tol)
    assert torch.allclose(f_out["weight_mean"], mile_ref["weight_mean"], **tol)
    assert f_out["num_errors"] is not None
    assert torch.allclose(f_out["num_errors"].float(), expected_errors, **tol)
    assert h_fused.grad is not None and h_ref.grad is not None
    assert w_fused.grad is not None and w_ref.grad is not None
    assert torch.allclose(h_fused.grad, h_ref.grad, **tol)
    assert torch.allclose(w_fused.grad, w_ref.grad, **tol)


def test_all_masked_batch_is_zero_and_finite() -> None:
    """Requirement: All-masked batch returns 0.0 for loss, ce_loss, z_loss with no NaN."""
    torch.manual_seed(7)
    h = torch.randn(2, 4, 6, requires_grad=True)
    w = torch.randn(11, 6, requires_grad=True)
    labels = torch.full((2, 4), -100, dtype=torch.long)

    out = FusedLinearMiLeLoss(gamma=1.0, chunk_size=3)(h, w, labels, z_loss_coeff=0.1)
    for key in ("loss", "ce_loss", "z_loss", "entropy_mean", "weight_mean"):
        assert out[key] is not None
        assert out[key].item() == 0.0
        assert torch.isfinite(out[key])
    assert torch.equal(out["per_token_loss"], torch.zeros(2, 4))
    (out["loss"] + out["z_loss"]).backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert w.grad is not None and torch.isfinite(w.grad).all()
