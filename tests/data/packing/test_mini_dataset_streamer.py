"""Unit tests for MiniDatasetStreamer."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from helion.data.packing.full_dataset_streamer import FullDatasetStreamer
from helion.data.packing.mini_dataset_streamer import MiniDatasetStreamer


def test_mini_dataset_streamer_inherits_and_samples_5pct_train_0p2pct_val(tmp_path: Path) -> None:
    """MiniDatasetStreamer subclasses FullDatasetStreamer and samples ~5% train / ~0.2% val."""
    assert issubclass(MiniDatasetStreamer, FullDatasetStreamer)
    real = MiniDatasetStreamer("configs/data/mixes/pretrain_mini.yaml")
    assert len(real.dataset_names) == 27
    assert real.held_out_fraction == pytest.approx(0.002)
    assert all(v == pytest.approx(0.05) for v in real.train_fractions.values())

    docs = [{"text": f"doc {i}"} for i in range(10_000)]
    mix_path = tmp_path / "mini.yaml"
    mix_path.write_text(
        yaml.safe_dump(
            {
                "name": "mini",
                "mode": "mini",
                "stages": {"stable": [{"dataset": "ds", "fraction": 0.05}]},
                "validation": {"held_out_fraction": 0.002},
            }
        ),
        encoding="utf-8",
    )
    streamer = MiniDatasetStreamer(mix_path=mix_path, source_factory=lambda _n, _p: docs)
    train_docs = set(streamer.build_sources("train")[0](tmp_path))
    val_docs = set(streamer.build_sources("validation")[0](tmp_path))
    assert train_docs.isdisjoint(val_docs)
    assert 350 <= len(train_docs) <= 650
    assert 5 <= len(val_docs) <= 40
