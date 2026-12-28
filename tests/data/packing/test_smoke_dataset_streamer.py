"""Unit tests for SmokeDatasetStreamer (0.7% train / 0.1% validation split)."""

from pathlib import Path

import yaml

from helion.data.packing.full_dataset_streamer import FullDatasetStreamer
from helion.data.packing.smoke_dataset_streamer import SmokeDatasetStreamer


def test_smoke_dataset_streamer_inherits_and_splits_disjointly(tmp_path: Path) -> None:
    """SmokeDatasetStreamer inherits FullDatasetStreamer with disjoint train/val slices."""
    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()
    (ds_dir / "tiny.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "tiny",
                "license": "apache-2.0",
                "domain": "english",
                "source": "dummy/tiny",
            }
        ),
        encoding="utf-8",
    )
    mix_path = tmp_path / "smoke_pretrain.yaml"
    mix_path.write_text(
        yaml.safe_dump(
            {
                "name": "smoke_pretrain",
                "mode": "smoke",
                "seed": 42,
                "stages": {
                    "stable": [{"dataset": "tiny", "fraction": 0.007}],
                    "anneal": [{"dataset": "tiny", "domain": "english"}],
                },
                "validation": {
                    "split": "validation",
                    "held_out_fraction": 0.001,
                    "cache_dir": str(tmp_path / "val"),
                },
            }
        ),
        encoding="utf-8",
    )
    docs = [{"text": f"doc_{i}"} for i in range(10_000)]
    streamer = SmokeDatasetStreamer(
        mix_path=mix_path,
        datasets_dir=ds_dir,
        source_factory=lambda _name, _yaml: iter(docs),
    )
    assert isinstance(streamer, FullDatasetStreamer)
    train_docs = list(streamer._iter_dataset_split("tiny", want_val=False))
    val_docs = list(streamer._iter_dataset_split("tiny", want_val=True))
    assert set(train_docs).isdisjoint(set(val_docs))
    assert 40 <= len(train_docs) <= 105
    assert 2 <= len(val_docs) <= 25


def test_shipped_smoke_pretrain_mix_yaml_has_expected_fractions() -> None:
    """configs/data/mixes/smoke_pretrain.yaml uses 0.7% train and 0.1% validation."""
    raw = yaml.safe_load(Path("configs/data/mixes/smoke_pretrain.yaml").read_text(encoding="utf-8"))
    assert raw["mode"] == "smoke"
    assert raw["validation"]["held_out_fraction"] == 0.001
    stable = raw["stages"]["stable"]
    assert len(stable) == 28
    assert all(entry["fraction"] == 0.007 for entry in stable)
