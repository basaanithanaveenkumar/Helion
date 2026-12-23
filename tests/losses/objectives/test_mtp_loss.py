"""Unit tests for Helion's Multi-Token Prediction MtpLoss objective."""

import torch

from helion.core.registry import LOSSES
from helion.losses.objectives.mtp_loss import MtpLoss


def test_mtp_loss_registered_in_losses_registry() -> None:
    """Spec §5 (M3 MtpLoss): MtpLoss is registered in LOSSES under 'mtp_loss'."""
    assert "mtp_loss" in LOSSES
    assert LOSSES.get("mtp_loss") is MtpLoss


def test_exact_future_offset_alignment_and_mean_aggregation() -> None:
    """Spec §5 (M3 MtpLoss): offset k aligns logits[:, :T-(k-1)] with labels[:, k-1:]."""
    criterion = MtpLoss(ignore_index=-100)
    vocab_size = 12
    # labels[b, t] is already t+1 target from PackedTokenDataset.
    labels = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 0]], dtype=torch.int64)
    seq_len = labels.shape[1]

    # Construct sharp +20 logits aligned to labels[:, k-1:] at positions :seq_len-(k-1).
    mtp_logits: dict[int, torch.Tensor] = {}
    for offset in (1, 2, 3):
        logits_k = torch.full((2, seq_len, vocab_size), -10.0)
        shift = offset - 1
        valid_len = seq_len - shift
        for b in range(2):
            for t in range(valid_len):
                target_tok = int(labels[b, t + shift].item())
                logits_k[b, t, target_tok] = 20.0
        logits_k.requires_grad_(True)
        mtp_logits[offset] = logits_k

    res = criterion(mtp_logits, labels)
    assert set(res.keys()) == {"loss", "per_offset_loss"}
    assert res["loss"].shape == ()
    assert set(res["per_offset_loss"].keys()) == {1, 2, 3}

    for offset in (1, 2, 3):
        assert res["per_offset_loss"][offset].shape == ()
        assert res["per_offset_loss"][offset].item() < 1e-4

    expected_mean = sum(res["per_offset_loss"][k] for k in (1, 2, 3)) / 3.0
    torch.testing.assert_close(res["loss"], expected_mean, atol=1e-6, rtol=1e-6)

    res["loss"].backward()
    for offset in (1, 2, 3):
        grad = mtp_logits[offset].grad
        assert grad is not None and torch.isfinite(grad).all()


def test_mtp_loss_respects_loss_mask_and_handles_short_sequences() -> None:
    """Spec §5 (M3 MtpLoss): applies shifted loss_mask cleanly without NaN."""
    torch.manual_seed(511)
    criterion = MtpLoss()
    mtp_logits = {1: torch.randn(2, 5, 10), 2: torch.randn(2, 5, 10)}
    labels = torch.randint(0, 10, (2, 5))
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0, 0.0]])

    res = criterion(mtp_logits, labels, loss_mask=mask)
    assert torch.isfinite(res["loss"])
    assert all(torch.isfinite(v) for v in res["per_offset_loss"].values())
