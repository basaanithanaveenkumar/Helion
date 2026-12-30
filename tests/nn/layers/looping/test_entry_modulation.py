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
    """On loop_idx=1, EntryModulation defaults to 1.0 * s_tilde (paper z_1 = 2*h_in)."""
    mod = EntryModulation(model_dim=16, d_cond=8)
    s_tilde = torch.randn(2, 4, 16)
    h_in = torch.randn(2, 4, 16)
    cond = torch.randn(1, 1, 8)
    out = mod(s_tilde, h_in, cond, loop_idx=1)
    torch.testing.assert_close(out, s_tilde)

    halved = EntryModulation(model_dim=16, d_cond=8, loop1_scale=0.5)
    torch.testing.assert_close(halved(s_tilde, h_in, cond, loop_idx=1), 0.5 * s_tilde)
    with pytest.raises(ValueError, match="loop1_scale"):
        EntryModulation(model_dim=16, d_cond=8, loop1_scale=0.0)


def test_entry_modulation_loop_two_normalizes_and_modulates() -> None:
    """On loop_idx=2, EntryModulation RMS-normalizes s_tilde and applies scale and reinject."""
    torch.manual_seed(0)
    mod = EntryModulation(model_dim=16, d_cond=8, eps=1e-6)
    s_tilde = torch.randn(2, 4, 16)
    h_in = torch.randn(2, 4, 16)
    cond = torch.randn(1, 1, 8)

    rms = s_tilde.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
    expected_zero_init = s_tilde / rms
    out_zero_init = mod(s_tilde, h_in, cond, loop_idx=2)
    assert out_zero_init.shape == s_tilde.shape
    assert torch.allclose(out_zero_init, expected_zero_init, atol=1e-6)

    with torch.no_grad():
        mod.scale.weight.normal_(0.0, 0.5)
        mod.reinject.weight.normal_(0.0, 0.5)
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


def test_entry_modulation_shift_is_opt_in_and_keeps_keys_by_default() -> None:
    """Default has no shift head (checkpoint keys unchanged); use_shift adds a zero-init head."""
    default = EntryModulation(model_dim=16, d_cond=8)
    assert not any(k.startswith("shift") for k in default.state_dict())
    shifted = EntryModulation(model_dim=16, d_cond=8, use_shift=True)
    assert "shift.weight" in shifted.state_dict()
    assert torch.count_nonzero(shifted.shift.weight) == 0


def test_entry_modulation_shift_is_identity_at_init_then_applies_mu_e() -> None:
    """Zero-init shift leaves loop>=2 output unchanged; a non-zero head adds mu_e(c)."""
    torch.manual_seed(0)
    base = EntryModulation(model_dim=16, d_cond=8)
    shifted = EntryModulation(model_dim=16, d_cond=8, use_shift=True)
    shifted.load_state_dict(base.state_dict(), strict=False)
    s_tilde, h_in, cond = torch.randn(2, 4, 16), torch.randn(2, 4, 16), torch.randn(1, 1, 8)
    torch.testing.assert_close(
        shifted(s_tilde, h_in, cond, loop_idx=2), base(s_tilde, h_in, cond, loop_idx=2)
    )
    with torch.no_grad():
        shifted.shift.weight.normal_(0.0, 0.5)
    expected = base(s_tilde, h_in, cond, loop_idx=2) + shifted.shift(cond)
    torch.testing.assert_close(shifted(s_tilde, h_in, cond, loop_idx=2), expected)
    # loop 1 is untouched by the shift (z_1 stays the one-loop checkpoint input).
    torch.testing.assert_close(
        shifted(s_tilde, h_in, cond, loop_idx=1), base(s_tilde, h_in, cond, loop_idx=1)
    )


def test_entry_modulation_shift_warm_starts_from_checkpoint_without_it() -> None:
    """A checkpoint saved before the shift head existed still loads (strict) as zeros."""
    old = EntryModulation(model_dim=16, d_cond=8)
    new = EntryModulation(model_dim=16, d_cond=8, use_shift=True)
    new.load_state_dict(old.state_dict())  # strict=True must not raise
    assert torch.count_nonzero(new.shift.weight) == 0


@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e3])
def test_entry_modulation_bf16_matches_fp32_rms_norm_across_scales(scale: float) -> None:
    """On loop_idx=2 in bfloat16, RMSNorm upcasts to fp32 (no NaN/Inf on tiny or large scales)."""
    torch.manual_seed(11)
    mod = EntryModulation(model_dim=16, d_cond=8, eps=1e-6).to(dtype=torch.bfloat16)
    s_tilde = (torch.randn(2, 4, 16) * scale).to(dtype=torch.bfloat16)
    h_in = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    cond = torch.randn(1, 1, 8, dtype=torch.bfloat16)

    out = mod(s_tilde, h_in, cond, loop_idx=2)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()

    x_fp32 = s_tilde.float()
    inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    expected = (x_fp32 * inv_rms).to(dtype=torch.bfloat16)
    torch.testing.assert_close(out, expected)
