"""Unit tests for the registered MeanLoss reduction op."""

import torch

from helion.core.registry import LOSSES
from helion.losses.composite.mean_loss import MeanLoss


def test_mean_loss_registered_and_computes_fp32_mean() -> None:
    """MeanLoss is registered under 'mean' and averages arbitrary-shape tensors in fp32."""
    assert LOSSES.get("mean") is MeanLoss
    loss_fn = MeanLoss()
    vals = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16)
    res = loss_fn(vals)
    assert set(res.keys()) == {"loss"}
    assert res["loss"].shape == ()
    assert res["loss"].dtype == torch.float32
    torch.testing.assert_close(res["loss"], torch.tensor(2.5))


def test_mean_loss_handles_empty_tensor() -> None:
    """MeanLoss returns a zero scalar instead of NaN for empty tensors."""
    res = MeanLoss()(torch.empty(0, dtype=torch.float32))
    assert res["loss"].shape == ()
    assert res["loss"].item() == 0.0
