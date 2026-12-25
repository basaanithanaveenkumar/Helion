"""Unit tests for ClipFraction rolling diagnostic metric."""

import pytest

from helion.core.registry import METRICS
from helion.metrics.diagnostics.clip_fraction import ClipFraction


def test_clip_fraction_tracks_rolling_window() -> None:
    """Computes rolling fraction of steps exceeding max_grad_norm."""
    assert METRICS.get("clip_fraction") is ClipFraction
    m = ClipFraction(max_grad_norm=1.0, window=4)
    assert m.compute() == {}
    for g in (0.5, 2.0, 3.0, 0.8):
        m.update({"grad_norm": g})
    assert m.compute() == {"optim/clip_fraction": 0.5}
    m.reset()
    assert m.compute() == {}
    with pytest.raises(ValueError):
        ClipFraction(max_grad_norm=0.0)
