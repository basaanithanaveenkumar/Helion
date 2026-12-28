"""Unit tests for FullDatasetStreamer."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest
import yaml

from helion.data.packing.full_dataset_streamer import FullDatasetStreamer
from helion.data.packing.rolling_producer import RollingProducer


def test_reads_pretrain_mix_full_mode_and_twelve_datasets() -> None:
    """Real pretrain.yaml has mode=full, all 27 permissive datasets, and 0.5% validation."""
    mix_path = Path("configs/data/mixes/pretrain.yaml")
    raw = yaml.safe_load(mix_path.read_text(encoding="utf-8"))
    assert raw["mode"] == "full"

    streamer = FullDatasetStreamer(mix_path=mix_path)
    assert streamer.dataset_names == [
        "mixturevitae",
        "cosmopedia",
        "stackv2_edu_python",
        "python_enhancement_proposals_filtered",
        "github_archive_filtered",
        "opc_fineweb_code_corpus",
        "stackv2",
        "common_corpus",
        "ultradata_code",
        "opc_annealing_corpus",
        "ultradata_math",
        "starcoderdata_python",
        "the_stack_dedup_python_permissive",
        "nemotron_code_concepts",
        "nemotron_unconditional_algo",
        "swallow_code_v2",
        "ultradata_code_l2_py",
        "starcoderdata_cpp",
        "starcoderdata_c",
        "starcoderdata_rust",
        "starcoderdata_go",
        "starcoderdata_typescript",
        "starcoderdata_javascript",
        "starcoderdata_shell",
        "starcoderdata_sql",
        "starcoderdata_github_issues",
        "starcoderdata_jupyter",
        "nemotron_specialized_generative",
        "nemotron_specialized_fact_seeking",
    ]
    assert streamer.held_out_fraction == pytest.approx(0.005)


def test_deterministic_98_2_split_with_zero_dropping(tmp_path: Path) -> None:
    """Train and validation sources are deterministic, disjoint, and cover 100% of docs."""
    mix_path = tmp_path / "mix.yaml"
    mix_path.write_text(
        yaml.safe_dump(
            {
                "name": "test_full",
                "mode": "full",
                "stages": {"stable": [{"dataset": "ds_a"}, {"dataset": "ds_b"}]},
                "validation": {"held_out_fraction": 0.02},
            }
        ),
        encoding="utf-8",
    )
    corpus = {
        "ds_a": [{"text": f"ds_a doc {i}"} for i in range(500)],
        "ds_b": [{"text": f"ds_b doc {i}"} for i in range(500)],
    }

    def _fake_factory(name: str, _yaml_path: Path) -> Iterable[dict[str, Any]]:
        yield from corpus[name]

    streamer = FullDatasetStreamer(mix_path=mix_path, source_factory=_fake_factory)
    train_docs_1 = [
        doc for src in streamer.build_sources("train") for doc in src(tmp_path)
    ]
    train_docs_2 = [
        doc for src in streamer.build_sources("train") for doc in src(tmp_path)
    ]
    val_docs = [
        doc for src in streamer.build_sources("validation") for doc in src(tmp_path)
    ]

    # Deterministic across repeated passes.
    assert train_docs_1 == train_docs_2
    # Disjoint and lossless (no document dropped or duplicated).
    all_expected = {f"{name} doc {i}" for name in corpus for i in range(500)}
    assert set(train_docs_1).isdisjoint(set(val_docs))
    assert set(train_docs_1) | set(val_docs) == all_expected
    assert len(train_docs_1) + len(val_docs) == 1000
    # Approximately 2% held out for validation.
    val_ratio = len(val_docs) / 1000.0
    assert 0.005 <= val_ratio <= 0.05


def test_integrates_offline_with_rolling_producer(tmp_path: Path) -> None:
    """FullDatasetStreamer callbacks plug directly into RollingProducer.produce."""
    mix_path = tmp_path / "mix.yaml"
    mix_path.write_text(
        yaml.safe_dump(
            {
                "name": "test_full",
                "mode": "full",
                "stages": {"stable": [{"dataset": "ds_a"}]},
                "validation": {"held_out_fraction": 0.0},
            }
        ),
        encoding="utf-8",
    )

    def _fake_factory(_name: str, _yaml_path: Path) -> Iterable[dict[str, Any]]:
        yield {"text": "1,2,3"}
        yield {"text": "4,5,6"}

    streamer = FullDatasetStreamer(mix_path=mix_path, source_factory=_fake_factory)
    producer = RollingProducer(
        cache_dir=tmp_path / "shards",
        budget_gb=0.01,
        shard_tokens=4,
        poll_seconds=0.002,
    )
    written = producer.produce(
        sources=streamer.build_sources("train"),
        encode_fn=lambda doc: [int(tok) for tok in doc.split(",")],
    )
    assert written == 2
    assert producer.done_path.is_file()


def test_rejects_invalid_split_name(tmp_path: Path) -> None:
    """build_sources raises ValueError for unsupported split names."""
    mix_path = tmp_path / "mix.yaml"
    mix_path.write_text(
        yaml.safe_dump({"stages": {"stable": [{"dataset": "ds_a"}]}}),
        encoding="utf-8",
    )
    streamer = FullDatasetStreamer(mix_path=mix_path)
    with pytest.raises(ValueError, match="split"):
        streamer.build_sources("test")
