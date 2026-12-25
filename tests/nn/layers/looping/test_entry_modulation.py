"""Unit tests for EntryModulation."""

import pytest
import torch

from helion.core.registry import LAYERS
from helion.nn.layers.looping.entry_modulation import EntryModulation


def test_entry_modulation_registered() -> None:
    """EntryModulation is registered in LAYERS under 'entry_modulation'."""
    assert "entry_modulation" in LAYERS
    assert LAYERS.get("entry_modulation") is EntryModulation


def test_entry_modulation_loop_one_unchanged() -> None:
    """On loop_idx=1, EntryModulation returns s_tilde unchanged."""
    mod = EntryModulation(model_dim=16, d_cond=8)
    s_tilde = torch.randn(2, 4, 16)
    h_in = torch.randn(2, 4, 16)
    cond = torch.randn(1, 1, 8)
    out = mod(s_tilde, h_in, cond, loop_idx=1)
    assert out is s_tilde


def test_entry_modulation_loop_two_normalizes_and_modulates() -> None:
    """On loop_idx=2, EntryModulation normalizes s_tilde and applies cond-driven scale and h_in."""
    torch.manual_seed(0)
    mod = EntryModulation(model_dim=16, d_cond=8)
    s_tilde = torch.randn(2, 4, 16)
    h_in = torch.randn(2, 4, 16)
    cond = torch.randn(1, 1, 8)

    # At zero-init, output equals RMSNorm(s_tilde).
    expected_zero_init = mod.norm(s_tilde)
    out_zero_init = mod(s_tilde, h_in, cond, loop_idx=2)
    assert out_zero_init.shape == s_tilde.shape
    assert torch.allclose(out_zero_init, expected_zero_init, atol=1e-6)

    # With non-zero projection weights, output depends on both cond and h_in.
    with torch.no_grad():
        mod.cond_proj.weight.normal_(0.0, 0.5)
        mod.cond_proj.bias.normal_(0.0, 0.2)
    out_a = mod(s_tilde, h_in, cond, loop_idx=2)
    out_b = mod(s_tilde, h_in * 2.0, cond, loop_idx=2)
    out_c = mod(s_tilde, h_in, cond * 2.0, loop_idx=2)
    assert not torch.allclose(out_a, expected_zero_init)
    assert not torch.allclose(out_a, out_b)
    assert not torch.allclose(out_a, out_c)


def test_entry_modulation_invalid_args_raise() -> None:
    """Invalid dimensions, mismatched shapes, or loop_idx < 1 raise ValueError."""
    with pytest.raises(ValueError, match="model_dim"):
        EntryModulation(model_dim=0, d_cond=8)
    with pytest.raises(ValueError, match="d_cond"):
        EntryModulation(model_dim=16, d_cond=0)

    mod = EntryModulation(model_dim=16, d_cond=8)
    with pytest.raises(ValueError, match="Shape mismatch"):
        mod(torch.randn(2, 4, 16), torch.randn(2, 3, 16), torch.randn(1, 1, 8), loop_idx=2)
    with pytest.raises(ValueError, match="loop_idx"):
        mod(torch.randn(2, 4, 16), torch.randn(2, 4, 16), torch.randn(1, 1, 8), loop_idx=0)
