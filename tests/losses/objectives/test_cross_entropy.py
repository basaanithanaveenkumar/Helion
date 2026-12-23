"""Unit tests for Helion's masked CrossEntropyLoss objective."""

import torch
import torch.nn.functional as F

from helion.core.registry import LOSSES
from helion.losses.objectives.cross_entropy import CrossEntropyLoss


def test_cross_entropy_registered_in_losses_registry() -> None:
    """Spec §5 (M3 CrossEntropyLoss): registered in LOSSES under 'cross_entropy'."""
    assert "cross_entropy" in LOSSES
    assert LOSSES.get("cross_entropy") is CrossEntropyLoss


def test_exact_unmasked_and_masked_cross_entropy_and_per_token_loss() -> None:
    """Spec §5 (M3 CrossEntropyLoss): returns scalar loss and (B, T) per_token_loss."""
    torch.manual_seed(501)
    criterion = CrossEntropyLoss(ignore_index=-100)
    logits = torch.randn(2, 5, 20, requires_grad=True)
    labels = torch.randint(0, 20, (2, 5))

    res = criterion(logits, labels)
    assert set(res.keys()) == {"loss", "per_token_loss"}
    assert res["loss"].shape == ()
    assert res["per_token_loss"].shape == (2, 5)

    ref = F.cross_entropy(logits.view(-1, 20), labels.view(-1), reduction="none").view(2, 5)
    # Matches PyTorch functional cross_entropy within fp32 tolerance (~1e-6).
    torch.testing.assert_close(res["per_token_loss"], ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(res["loss"], ref.mean(), atol=1e-6, rtol=1e-6)

    # Masking via both loss_mask=0.0 and ignore_index=-100 zeros masked positions.
    masked_labels = labels.clone()
    masked_labels[0, 0] = -100
    loss_mask = torch.ones(2, 5, dtype=torch.float32)
    loss_mask[1, 3:] = 0.0

    masked_res = criterion(logits, masked_labels, loss_mask=loss_mask)
    assert masked_res["per_token_loss"][0, 0].item() == 0.0
    assert torch.count_nonzero(masked_res["per_token_loss"][1, 3:]).item() == 0

    active = (masked_labels != -100).float() * loss_mask
    expected_mean = (ref * active).sum() / active.sum()
    torch.testing.assert_close(masked_res["loss"], expected_mean, atol=1e-6, rtol=1e-6)

    masked_res["loss"].backward()
    assert logits.grad is not None
    assert torch.count_nonzero(logits.grad[0, 0]).item() == 0
    assert torch.count_nonzero(logits.grad[1, 3:]).item() == 0


def test_all_masked_batch_returns_zero_without_nan() -> None:
    """Spec §5 (M3 CrossEntropyLoss): all-masked batch yields 0.0 loss and zero NaNs."""
    criterion = CrossEntropyLoss(ignore_index=-100)
    logits = torch.randn(2, 4, 12, requires_grad=True)
    labels = torch.full((2, 4), -100, dtype=torch.int64)

    res = criterion(logits, labels, loss_mask=torch.zeros(2, 4))
    assert not torch.isnan(res["loss"]).any()
    assert res["loss"].item() == 0.0
