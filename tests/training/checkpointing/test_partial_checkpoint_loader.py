"""Tests for PartialCheckpointLoader key matching, shape mismatches, and reporting."""

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from helion.training.checkpointing.partial_checkpoint_loader import PartialCheckpointLoader


class _SmallModel(nn.Module):
    def __init__(self, hidden: int = 8, extra: bool = False) -> None:
        super().__init__()
        self.proj = nn.Linear(4, hidden)
        self.extra = nn.Linear(hidden, hidden) if extra else None


def test_load_matching_copies_shared_and_reports_unmatched() -> None:
    src = _SmallModel(hidden=8, extra=False)
    dst = _SmallModel(hidden=8, extra=True)
    with torch.no_grad():
        src.proj.weight.fill_(1.5)
        src.proj.bias.fill_(-0.25)
        dst.extra.weight.fill_(3.0)

    ckpt_state = dict(src.state_dict())
    ckpt_state["stale_key"] = torch.zeros(2, 2)
    report = PartialCheckpointLoader.load_matching(dst, ckpt_state)

    assert report["matched"] == ["proj.bias", "proj.weight"]
    assert report["missing"] == ["extra.bias", "extra.weight"]
    assert report["unexpected"] == ["stale_key"]
    assert report["shape_mismatch"] == []
    assert torch.allclose(dst.proj.weight, torch.full_like(dst.proj.weight, 1.5))
    assert torch.allclose(dst.extra.weight, torch.full_like(dst.extra.weight, 3.0))
    assert PartialCheckpointLoader.unmatched_parameter_names(dst, report) == [
        "extra.weight",
        "extra.bias",
    ]


def test_load_matching_skips_shape_mismatch() -> None:
    src = _SmallModel(hidden=6)
    dst = _SmallModel(hidden=8)
    with torch.no_grad():
        dst.proj.weight.fill_(2.0)

    report = PartialCheckpointLoader.load_matching(dst, src.state_dict())
    assert report["matched"] == []
    assert report["shape_mismatch"] == ["proj.bias", "proj.weight"]
    assert torch.allclose(dst.proj.weight, torch.full_like(dst.proj.weight, 2.0))


def test_load_from_file_supports_wrapped_and_missing(tmp_path: Path) -> None:
    src = _SmallModel(hidden=8, extra=False)
    dst = _SmallModel(hidden=8, extra=True)
    ckpt_path = tmp_path / "init.pt"
    torch.save({"model": src.state_dict(), "step": 42}, ckpt_path)

    report = PartialCheckpointLoader.load_from_file(dst, ckpt_path)
    assert len(report["matched"]) == 2
    assert len(report["missing"]) == 2

    with pytest.raises(FileNotFoundError):
        PartialCheckpointLoader.load_from_file(dst, tmp_path / "does_not_exist.pt")
