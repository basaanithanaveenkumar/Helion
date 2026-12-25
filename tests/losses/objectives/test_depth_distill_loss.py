"""Unit tests for DepthDistillLoss."""

import pytest
import torch

from helion.core.registry import LOSSES
from helion.losses.objectives.depth_distill_loss import DepthDistillLoss


def test_depth_distill_loss_registered() -> None:
    """DepthDistillLoss is registered in LOSSES under 'depth_distill_loss'."""
    assert "depth_distill_loss" in LOSSES
    assert LOSSES.get("depth_distill_loss") is DepthDistillLoss


def test_depth_distill_loss_zero_when_equal_positive_when_different() -> None:
    """KL is zero when student == teacher and strictly positive when logits differ."""
    torch.manual_seed(0)
    loss_fn = DepthDistillLoss(temperature=1.0)
    logits = torch.randn(2, 4, 8)

    same = loss_fn(logits, logits.clone())
    assert torch.isclose(same["loss"], torch.tensor(0.0), atol=1e-6)
    assert same["per_token_loss"].shape == (2, 4)

    diff = loss_fn(logits, logits + 0.5 * torch.randn_like(logits))
    assert float(diff["loss"].item()) > 0.0


def test_depth_distill_loss_masks_ignore_index_and_loss_mask() -> None:
    """Ignore positions with ignore_index=-100 or loss_mask=0 from per-token and scalar loss."""
    torch.manual_seed(0)
    loss_fn = DepthDistillLoss(temperature=1.0, ignore_index=-100)
    student = torch.randn(1, 4, 6)
    teacher = torch.randn(1, 4, 6)
    labels = torch.tensor([[1, -100, 2, 3]])
    loss_mask = torch.tensor([[1.0, 1.0, 0.0, 1.0]])

    out = loss_fn(student, teacher, labels=labels, loss_mask=loss_mask)
    per_tok = out["per_token_loss"]
    assert per_tok[0, 1].item() == 0.0
    assert per_tok[0, 2].item() == 0.0
    expected_mean = (per_tok[0, 0] + per_tok[0, 3]) / 2.0
    assert torch.isclose(out["loss"], expected_mean, atol=1e-6)


def test_depth_distill_loss_temperature_scaling_and_validation() -> None:
    """Temperature scaling changes loss value and non-positive temperature raises ValueError."""
    torch.manual_seed(0)
    student = torch.randn(2, 3, 8)
    teacher = torch.randn(2, 3, 8)

    loss_t1 = DepthDistillLoss(temperature=1.0)(student, teacher)["loss"]
    loss_t2 = DepthDistillLoss(temperature=2.0)(student, teacher)["loss"]
    assert not torch.isclose(loss_t1, loss_t2)

    with pytest.raises(ValueError, match="temperature"):
        DepthDistillLoss(temperature=0.0)
    with pytest.raises(ValueError, match="temperature"):
        DepthDistillLoss(temperature=-1.0)
