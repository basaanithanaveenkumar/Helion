"""Unit tests for Helion's Meta/Gloeckle-style parallel MtpHead."""

import pytest
import torch

from helion.core.registry import BLOCKS
from helion.nn.blocks.heads.mtp_head import MtpHead


def test_mtp_head_registered_in_blocks_registry() -> None:
    """Spec §5 (M3 MtpHead): MtpHead is registered in BLOCKS under 'mtp_head'."""
    assert "mtp_head" in BLOCKS
    assert BLOCKS.get("mtp_head") is MtpHead


def test_parallel_offset_keys_shapes_and_independent_head_gradients() -> None:
    """Spec §5 (M3 MtpHead): returns {1..num_offsets: (B, T, V)} via independent trunks."""
    torch.manual_seed(481)
    head = MtpHead(model_dim=16, vocab_size=40, num_offsets=4)
    assert head.num_offsets == 4

    hidden = torch.randn(2, 6, 16, requires_grad=True)
    outputs = head(hidden)
    assert set(outputs.keys()) == {1, 2, 3, 4}
    for offset in (1, 2, 3, 4):
        assert outputs[offset].shape == (2, 6, 40)

    assert not torch.allclose(outputs[1], outputs[2])

    # Backprop through offset 2 only: offset 2 and shared norm get grads; others stay None/0.
    outputs[2].pow(2).sum().backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
    nonzero_params = sum(
        1 for p in head.parameters() if p.grad is not None and p.grad.abs().sum().item() > 0.0
    )
    unactivated_params = sum(
        1 for p in head.parameters() if p.grad is None or p.grad.abs().sum().item() == 0.0
    )
    assert nonzero_params >= 2
    assert unactivated_params >= 3  # Trunks/unembeds for offsets 1, 3, 4 receive no grad.


@pytest.mark.parametrize(
    ("model_dim", "vocab_size", "num_offsets"),
    [(0, 32, 4), (16, 0, 4), (16, 32, 0), (16, 32, -2)],
)
def test_invalid_mtp_head_args_raise_value_error(
    model_dim: int,
    vocab_size: int,
    num_offsets: int,
) -> None:
    """Spec §5 (M3 MtpHead): invalid dimensions or num_offsets < 1 raises ValueError."""
    with pytest.raises(ValueError):
        MtpHead(model_dim=model_dim, vocab_size=vocab_size, num_offsets=num_offsets)


def test_mtp_head_use_norm_false_skips_internal_shared_rms_norm() -> None:
    """Spec §9.3: use_norm=False sets shared_norm=None to avoid double RMSNorm after OutputNorm."""
    torch.manual_seed(482)
    head = MtpHead(model_dim=16, vocab_size=32, num_offsets=2, use_norm=False)
    assert head.shared_norm is None

    hidden = torch.randn(2, 4, 16)
    out = head(hidden)
    assert torch.equal(out[1], head.unembeds[0](head.trunks[0](hidden)))
    torch.testing.assert_close(head(2.0 * hidden)[2], 2.0 * out[2], atol=1e-6, rtol=1e-6)
