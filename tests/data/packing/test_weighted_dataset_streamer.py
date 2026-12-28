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


def test_interleave_mixes_only_at_sequence_boundary_not_mid_sequence(tmp_path: Path) -> None:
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
                "interleave_unit_tokens": 4,
                "total_tokens": 40,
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
    tok_map = {"EN": 10, "PY": 20, "MA": 30}
    data = {
        "en": [{"text": f"EN_{i}"} for i in range(40)],
        "py": [{"text": f"PY_{i}"} for i in range(40)],
        "ma": [{"text": f"MA_{i}"} for i in range(40)],
    }
    streamer = WeightedDatasetStreamer(
        mix, datasets_dir=ds_dir, source_factory=lambda name, _p: data[name]
    )
    sources = streamer.build_sources("train")
    assert len(sources) == 3
    assert all(getattr(s, "interleave_weight", None) is not None for s in sources)
    assert all(s.interleave_unit_tokens == 4 for s in sources)  # type: ignore[attr-defined]

    import numpy as np

    producer = RollingProducer(cache_dir=tmp_path / "cache", budget_gb=0.01, shard_tokens=40)
    written = producer.produce(sources, encode_fn=lambda s: [tok_map[s[:2]]])
    assert written == 1
    arr = np.fromfile(tmp_path / "cache" / "shard_000000.bin", dtype=np.uint16)
    assert len(arr) == 40
    # Every 4-token sequence comes strictly from ONE single domain (never mixed mid-sequence).
    seq_domains = [set(arr[i : i + 4].tolist()) for i in range(0, 40, 4)]
    assert all(len(d) == 1 for d in seq_domains)
    # Deficit scheduling tracks target 60/25/15 proportions closely across 10 sequences.
    counts = {tok: int((arr == tok).sum()) for tok in (10, 20, 30)}
    assert counts[10] == 24  # 60% of 40
    assert counts[20] >= 8   # ~25% of 40
    assert counts[30] >= 4   # ~15% of 40
    assert (tmp_path / "cache" / "interleave_state.json").is_file()


def test_exhausted_stream_raises_loudly_by_default_when_capped(tmp_path: Path) -> None:
    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()
    for name, domain in (("en", "english"), ("ma", "math")):
        (ds_dir / f"{name}.yaml").write_text(
            yaml.safe_dump({"name": name, "hf_repo": "x/y", "license": "mit", "domain": domain}),
            encoding="utf-8",
        )
    mix = tmp_path / "cap.yaml"
    mix.write_text(
        yaml.safe_dump(
            {
                "name": "cap",
                "mode": "weighted",
                "interleave": True,
                "interleave_unit_tokens": 4,
                "total_tokens": 20,
                "validation": {"held_out_fraction": 0.0},
                "stages": {
                    "stable": [
                        {"dataset": "en", "weight": 0.5},
                        {"dataset": "ma", "weight": 0.5},
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    data = {"en": [{"text": f"E{i}"} for i in range(20)], "ma": [{"text": "M0"}]}
    streamer = WeightedDatasetStreamer(
        mix, datasets_dir=ds_dir, source_factory=lambda name, _p: data[name]
    )
    producer = RollingProducer(cache_dir=tmp_path / "cache", budget_gb=0.01, shard_tokens=20)
    with pytest.raises(RuntimeError, match="refusing to drop stream"):
        producer.produce(streamer.build_sources("train"), encode_fn=lambda _s: [1])


def test_wsd_phase_configs_use_100_percent_datasets() -> None:
    p1 = WeightedDatasetStreamer("configs/data/mixes/wsd_phase1_stable.yaml")
    p2 = WeightedDatasetStreamer("configs/data/mixes/wsd_phase2_cooldown.yaml")
    assert p1.total_tokens is None and p1.on_exhaust == "finish"
    assert p2.total_tokens is None and p2.on_exhaust == "finish"
    assert p1.interleave is True and p1.interleave_unit_tokens == 8192
    assert p2.interleave is True and p2.interleave_unit_tokens == 8192


def test_wsd_pretrain_disjoint_90_10_phase_split_covers_100_percent(tmp_path: Path) -> None:
    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()
    for name, domain in (("shared", "english"), ("p1_only", "english"), ("p2_only", "code")):
        (ds_dir / f"{name}.yaml").write_text(
            yaml.safe_dump({"name": name, "hf_repo": "x/y", "license": "mit", "domain": domain}),
            encoding="utf-8",
        )
    mix = tmp_path / "wsd.yaml"
    mix.write_text(
        yaml.safe_dump(
            {
                "name": "wsd",
                "mode": "weighted",
                "interleave": True,
                "total_tokens": None,
                "cooldown_fraction": 0.10,
                "validation": {"held_out_fraction": 0.0},
                "stages": {
                    "stable": [
                        {"dataset": "shared", "weight": 0.5},
                        {"dataset": "p1_only", "weight": 0.5},
                    ],
                    "cooldown": [
                        {"dataset": "shared", "weight": 0.5},
                        {"dataset": "p2_only", "weight": 0.5},
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    docs = {
        "shared": [{"text": f"S{i}"} for i in range(1000)],
        "p1_only": [{"text": f"A{i}"} for i in range(100)],
        "p2_only": [{"text": f"B{i}"} for i in range(100)],
    }
    streamer = WeightedDatasetStreamer(
        mix, datasets_dir=ds_dir, source_factory=lambda name, _p: docs[name]
    )
    p1_sources = streamer.build_sources("train")
    p2_sources = streamer.build_cooldown_sources()
    assert p2_sources[0].state_filename == "interleave_state_cooldown.json"  # type: ignore[attr-defined]
    s1 = set(p1_sources[0](tmp_path))
    s2 = set(p2_sources[0](tmp_path))
    # Strictly disjoint, union = 100%, roughly 90% / 10%.
    assert s1.isdisjoint(s2)
    assert len(s1 | s2) == 1000
    assert 70 <= len(s2) <= 130
    # Unshared datasets stay 100% in their own phase.
    assert len(list(p1_sources[1](tmp_path))) == 100
    assert len(list(p2_sources[1](tmp_path))) == 100
