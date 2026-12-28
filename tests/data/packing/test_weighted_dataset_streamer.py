"""Unit tests for ``WeightedDatasetStreamer`` and ``RollingProducer`` token budgets."""

from pathlib import Path

import pytest
import yaml

from helion.data.packing.rolling_producer import RollingProducer
from helion.data.packing.weighted_dataset_streamer import WeightedDatasetStreamer


def test_loads_pretrain_5b_and_70b_configs_with_exact_budgets() -> None:
    s5 = WeightedDatasetStreamer("configs/data/mixes/pretrain_5b.yaml")
    s70 = WeightedDatasetStreamer("configs/data/mixes/pretrain_70b.yaml")
    expected_order = [
        "fineweb_edu",
        "cosmopedia",
        "mixturevitae",
        "common_corpus",
        "ultradata_math",
        "swallow_code_v2",
        "ultradata_code_l2_py",
        "nemotron_code_concepts",
        "stackv2_edu_python",
    ]
    assert s5.dataset_names == expected_order
    assert s70.dataset_names == expected_order
    assert sum(s5.token_budgets) == 5_000_000_000
    assert sum(s70.token_budgets) == 70_000_000_000
    assert s5.token_budgets[0] == 1_000_000_000
    assert s5.token_budgets[4] == 750_000_000
    assert s70.token_budgets[0] == 14_000_000_000
    assert s70.token_budgets[4] == 10_500_000_000
    assert s5.dedup_code is True
    assert s70.dedup_code is True


def test_rejects_weights_not_summing_to_one(tmp_path: Path) -> None:
    mix = tmp_path / "bad.yaml"
    mix.write_text(
        yaml.safe_dump(
            {
                "name": "bad",
                "mode": "weighted",
                "total_tokens": 1000,
                "stages": {"stable": [{"dataset": "a", "weight": 0.6}]},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="sum to 1.0"):
        WeightedDatasetStreamer(mix)


def test_deduplicates_code_datasets_and_enforces_rolling_budget(tmp_path: Path) -> None:
    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()
    for name, domain in (("c1", "code"), ("c2", "code")):
        (ds_dir / f"{name}.yaml").write_text(
            yaml.safe_dump({"name": name, "hf_repo": "x/y", "license": "mit", "domain": domain}),
            encoding="utf-8",
        )
    mix = tmp_path / "mix.yaml"
    mix.write_text(
        yaml.safe_dump(
            {
                "name": "w",
                "mode": "weighted",
                "total_tokens": 10,
                "dedup_code": True,
                "validation": {"held_out_fraction": 0.0},
                "stages": {
                    "stable": [
                        {"dataset": "c1", "weight": 0.5},
                        {"dataset": "c2", "weight": 0.5},
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    data = {
        "c1": [{"text": "def f(): return 1"}, {"text": "def g(): return 2"}],
        "c2": [{"text": "def f(): return 1"}, {"text": "def h(): return 3"}],
    }
    streamer = WeightedDatasetStreamer(
        mix,
        datasets_dir=ds_dir,
        source_factory=lambda name, _p: data[name],
    )
    sources = streamer.build_sources("train")
    assert [s.max_tokens for s in sources] == [5, 5]  # type: ignore[attr-defined]
    docs_c1 = list(sources[0](tmp_path))
    docs_c2 = list(sources[1](tmp_path))
    assert docs_c1 == ["def f(): return 1", "def g(): return 2"]
    assert docs_c2 == ["def h(): return 3"]

    # Fresh streamer so seen-code hashes start empty for the RollingProducer budget check.
    producer_streamer = WeightedDatasetStreamer(
        mix,
        datasets_dir=ds_dir,
        source_factory=lambda name, _p: data[name],
    )
    producer_sources = producer_streamer.build_sources("train")
    producer = RollingProducer(cache_dir=tmp_path / "cache", budget_gb=0.01, shard_tokens=10)
    written = producer.produce(producer_sources, encode_fn=lambda s: [1] * 20)
    assert written == 1
    entries = producer.manifest.load_entries()
    assert sum(int(e["num_tokens"]) for e in entries) == 10


def test_interleave_mixes_all_domains_for_batch_size_one(tmp_path: Path) -> None:
    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()
    for name, domain in (("en", "english"), ("py", "code"), ("ma", "math")):
        (ds_dir / f"{name}.yaml").write_text(
            yaml.safe_dump({"name": name, "hf_repo": "x/y", "license": "mit", "domain": domain}),
            encoding="utf-8",
        )
    mix = tmp_path / "interleaved.yaml"
    mix.write_text(
        yaml.safe_dump(
            {
                "name": "wsd",
                "mode": "weighted",
                "interleave": True,
                "max_doc_chars": 20,
                "total_tokens": 60,
                "dedup_code": True,
                "validation": {"held_out_fraction": 0.0},
                "stages": {
                    "stable": [
                        {"dataset": "en", "weight": 0.60},
                        {"dataset": "py", "weight": 0.25},
                        {"dataset": "ma", "weight": 0.15},
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    data = {
        "en": [{"text": f"EN_DOC_{i}"} for i in range(60)],
        "py": [{"text": f"PY_DOC_{i}"} for i in range(60)],
        "ma": [{"text": f"MA_DOC_{i}"} for i in range(60)],
    }
    streamer = WeightedDatasetStreamer(
        mix, datasets_dir=ds_dir, source_factory=lambda name, _p: data[name]
    )
    sources = streamer.build_sources("train")
    assert len(sources) == 1
    assert sources[0].max_tokens == 60  # type: ignore[attr-defined]
    sample = list(sources[0](tmp_path))
    assert any(d.startswith("EN_DOC_") for d in sample)
    assert any(d.startswith("PY_DOC_") for d in sample)
    assert any(d.startswith("MA_DOC_") for d in sample)
    # Single packed batch=1 sequence hits exact token budget.
    producer = RollingProducer(cache_dir=tmp_path / "cache", budget_gb=0.01, shard_tokens=60)
    written = producer.produce(sources, encode_fn=lambda _s: [1, 2])
    assert written == 1
    assert sum(int(e["num_tokens"]) for e in producer.manifest.load_entries()) == 60
