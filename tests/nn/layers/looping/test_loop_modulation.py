"""Unit tests for zero-initialized LoopModulation layer."""

import pytest
import torch

from helion.core.registry import LAYERS
from helion.nn.layers.looping.loop_modulation import LoopModulation


def test_loop_modulation_is_identity_at_init() -> None:
    """Zero-init projection makes LoopModulation an exact identity at initialization."""
    assert LAYERS.get("loop_modulation") is LoopModulation
    mod = LoopModulation(model_dim=16)
    x = torch.randn(2, 5, 16)
    out = mod(x, tau=0.5, kappa=0.75)
    torch.testing.assert_close(out, x)
    with pytest.raises(ValueError):
        LoopModulation(model_dim=0)
