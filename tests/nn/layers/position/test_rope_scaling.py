"""Unit tests for ``RopeScaling`` (verifying ABF and YaRN are distinct)."""

import pytest
import torch

from helion.nn.layers.position.rope_scaling import RopeScaling


def test_abf_vs_yarn_produce_distinct_inv_freq_and_mscale() -> None:
    base = RopeScaling(mode="none", base_theta=10000.0).compute_inv_freq(head_dim=64)
    abf = RopeScaling(mode="abf", base_theta=10000.0, scale_factor=4.0)
    yarn = RopeScaling(mode="yarn", base_theta=10000.0, scale_factor=4.0, original_max_seq_len=8192)

    inv_abf = abf.compute_inv_freq(head_dim=64)
    inv_yarn = yarn.compute_inv_freq(head_dim=64)
    assert inv_abf.shape == (32,)
    assert inv_yarn.shape == (32,)
    assert abf.attention_scale() == pytest.approx(1.0)
    assert yarn.attention_scale() > 1.0
    assert not torch.allclose(inv_abf, base)
    assert not torch.allclose(inv_yarn, base)
    assert not torch.allclose(inv_abf, inv_yarn)


def test_rejects_invalid_mode_and_odd_head_dim() -> None:
    with pytest.raises(ValueError, match="mode"):
        RopeScaling(mode="linear")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="even"):
        RopeScaling(mode="abf").compute_inv_freq(head_dim=63)
