"""Unit tests for RngState deterministic seeding and weights_only-safe snapshots (§5 M4)."""

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from helion.training.checkpointing.rng_state import RngState


def test_rng_state_seed_all_is_deterministic() -> None:
    """Requirement: M4 RngState — seed_all reproduces identical Python, NumPy, Torch draws."""
    RngState.seed_all(1234)
    py_first = [random.random() for _ in range(3)]
    np_first = np.random.rand(4)
    torch_first = torch.randn(4)

    RngState.seed_all(1234)
    py_second = [random.random() for _ in range(3)]
    np_second = np.random.rand(4)
    torch_second = torch.randn(4)

    assert py_first == py_second
    assert np.allclose(np_first, np_second)
    assert torch.allclose(torch_first, torch_second)

    RngState.seed_all(9999)
    assert not torch.allclose(torch_first, torch.randn(4))


def test_rng_state_capture_weights_only_roundtrip_and_restore(tmp_path: Path) -> None:
    """Requirement: M4 RngState — capture is weights_only=True safe and restore matches draws."""
    RngState.seed_all(42)
    _ = (random.random(), np.random.rand(2), torch.randn(2))
    snapshot = RngState.capture()

    ckpt_file = tmp_path / "rng_state.pt"
    torch.save(snapshot, ckpt_file)
    reloaded = torch.load(ckpt_file, map_location="cpu", weights_only=True)

    expected_py = random.random()
    expected_np = np.random.rand(5)
    expected_torch = torch.randn(5)

    RngState.restore(reloaded)
    assert random.random() == pytest.approx(expected_py, rel=0.0, abs=0.0)
    assert np.array_equal(np.random.rand(5), expected_np)
    assert torch.equal(torch.randn(5), expected_torch)


def test_rng_state_restore_none_is_noop() -> None:
    """Requirement: M4 RngState — restore(None) safely no-ops without error."""
    RngState.seed_all(7)
    RngState.restore(None)
    sample = torch.randn(2)
    assert sample.shape == (2,)
