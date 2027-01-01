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


def test_build_sources_fast_skip_flag_and_skip_docs_forwarding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fast-resume: supports_fast_skip reflects source_factory and forwards skip_docs."""
    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()
    (ds_dir / "en.yaml").write_text(
        yaml.safe_dump({"name": "en", "hf_repo": "x/y", "license": "mit", "domain": "english"}),
        encoding="utf-8",
    )
    mix = tmp_path / "mix.yaml"
    mix.write_text(
        yaml.safe_dump(
            {
                "name": "fast_skip_mix",
                "mode": "weighted",
                "interleave": True,
                "total_tokens": None,
                "validation": {"held_out_fraction": 0.0},
                "stages": {
                    "stable": [{"dataset": "en", "weight": 1.0}],
                    "cooldown": [{"dataset": "en", "weight": 1.0}],
                },
            }
        ),
        encoding="utf-8",
    )

    custom_streamer = WeightedDatasetStreamer(
        mix,
        datasets_dir=ds_dir,
        source_factory=lambda _name, _path: [{"text": "custom"}],
    )
    custom_train = custom_streamer.build_sources("train")
    custom_cool = custom_streamer.build_cooldown_sources()
    assert custom_train[0].supports_fast_skip is False  # type: ignore[attr-defined]
    assert custom_cool[0].supports_fast_skip is False  # type: ignore[attr-defined]

    default_streamer = WeightedDatasetStreamer(mix, datasets_dir=ds_dir)
    factory_calls: list[tuple[str, Path, int]] = []

    def _spy_default_factory(
        dataset_name: str, dataset_yaml: Path, skip_rows: int = 0
    ) -> list[dict[str, str]]:
        factory_calls.append((dataset_name, dataset_yaml, skip_rows))
        return [{"text": f"doc_{i}"} for i in range(skip_rows, skip_rows + 3)]

    monkeypatch.setattr(default_streamer, "_default_factory", _spy_default_factory)

    train_sources = default_streamer.build_sources("train")
    cool_sources = default_streamer.build_cooldown_sources()
    assert train_sources[0].supports_fast_skip is True  # type: ignore[attr-defined]
    assert cool_sources[0].supports_fast_skip is True  # type: ignore[attr-defined]

    train_docs = list(train_sources[0](tmp_path, skip_docs=42))  # type: ignore[call-arg]
    cool_docs = list(cool_sources[0](tmp_path, skip_docs=7))  # type: ignore[call-arg]
    assert train_docs == ["doc_42", "doc_43", "doc_44"]
    assert cool_docs == ["doc_7", "doc_8", "doc_9"]
    assert factory_calls == [
        ("en", ds_dir / "en.yaml", 42),
        ("en", ds_dir / "en.yaml", 7),
    ]


def test_raw_row_hashing_zero_val_leakage_under_filtering_and_fast_skip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review #63: PretrainPreparer & fast-skipped streamer agree on train/val under filtering."""
    from collections.abc import Iterator

    from helion.cli.pretrain_preparer import PretrainPreparer
    from helion.data.datasets.hf_text_dataset import HfTextDataset
    from helion.data.packing.full_dataset_streamer import FullDatasetStreamer

    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()
    (ds_dir / "filtered_en.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "filtered_en",
                "hf_repo": "x/y",
                "license": "mit",
                "domain": "english",
                "filters": {"min_chars": 5},
            }
        ),
        encoding="utf-8",
    )
    (ds_dir / "plain_en.yaml").write_text(
        yaml.safe_dump(
            {"name": "plain_en", "hf_repo": "x/y", "license": "mit", "domain": "english"}
        ),
        encoding="utf-8",
    )
    mix = tmp_path / "mix.yaml"
    mix.write_text(
        yaml.safe_dump(
            {
                "name": "leak_check",
                "mode": "weighted",
                "interleave": True,
                "total_tokens": None,
                "validation": {"held_out_fraction": 0.25},
                "stages": {
                    "stable": [
                        {"dataset": "filtered_en", "weight": 0.5},
                        {"dataset": "plain_en", "weight": 0.5},
                    ]
                },
            }
        ),
        encoding="utf-8",
    )

    class _FilteredRawDataset:
        """Simulates HfTextDataset filtering every even raw row while tracking rows_consumed."""

        def __init__(self, total_raw: int = 80, skip_rows: int = 0) -> None:
            self._total_raw = total_raw
            self._skip_rows = skip_rows
            self.rows_consumed = skip_rows

        def __iter__(self) -> Iterator[dict[str, str]]:
            for raw_idx in range(self._skip_rows, self._total_raw):
                self.rows_consumed = raw_idx + 1
                if raw_idx % 2 == 0:
                    continue
                yield {"text": f"doc_raw_{raw_idx}"}

    class _DummyTokenizer:
        def encode(self, text: str) -> list[int]:
            del text
            return [1]

    monkeypatch.setattr(
        HfTextDataset,
        "from_yaml",
        classmethod(
            lambda _cls, _path, policy=None, max_bytes=None, skip_rows=0: _FilteredRawDataset(
                total_raw=80, skip_rows=skip_rows
            )
        ),
    )

    preparer = PretrainPreparer(
        train_cache_dir=tmp_path / "train_cache",
        val_cache_dir=tmp_path / "val_cache",
        data_mix_path=mix,
        datasets_dir=ds_dir,
    )
    val_cfg = {
        "total_tokens": 1000,
        "held_out_fraction": 0.25,
        "sources": [{"dataset": "filtered_en", "domain": "english"}],
    }
    preparer_val = preparer._collect_equal_domain_val(val_cfg, _DummyTokenizer())  # type: ignore[arg-type]
    preparer_val_texts = {str(r["text"]) for r in preparer_val}
    expected_val_texts = {
        f"doc_raw_{i}"
        for i in range(1, 80, 2)
        if FullDatasetStreamer.is_validation_doc("filtered_en", i, 0.25)
    }
    assert preparer_val_texts == expected_val_texts
    assert len(preparer_val_texts) > 0

    streamer = WeightedDatasetStreamer(mix, datasets_dir=ds_dir)
    train_sources = streamer.build_sources("train")
    val_sources = streamer.build_sources("val")
    assert train_sources[0].has_filters is True  # type: ignore[attr-defined]
    assert train_sources[1].has_filters is False  # type: ignore[attr-defined]

    train_full = list(train_sources[0](tmp_path, skip_docs=0))  # type: ignore[call-arg]
    val_full = list(val_sources[0](tmp_path, skip_docs=0))  # type: ignore[call-arg]
    assert set(val_full) == preparer_val_texts
    assert set(train_full).isdisjoint(preparer_val_texts)
    assert len(train_full) + len(val_full) == 40
    assert train_sources[0].get_raw_rows() == 80  # type: ignore[attr-defined]

    # Fast-skipping first 24 raw rows preserves exact train/val partition with zero leakage.
    train_resumed = list(train_sources[0](tmp_path, skip_docs=24))  # type: ignore[call-arg]
    val_resumed = list(val_sources[0](tmp_path, skip_docs=24))  # type: ignore[call-arg]
    assert set(train_resumed).isdisjoint(preparer_val_texts)
    assert train_resumed == [t for t in train_full if int(t.split("_")[-1]) >= 24]
    assert val_resumed == [t for t in val_full if int(t.split("_")[-1]) >= 24]
    assert train_sources[0].get_raw_rows() == 80  # type: ignore[attr-defined]

    # Incremental iteration updates get_raw_rows() to the exact consumed raw row count.
    fresh_sources = streamer.build_sources("train")
    it = iter(fresh_sources[0](tmp_path, skip_docs=24))  # type: ignore[call-arg]
    first_doc = next(it)
    first_raw_idx = int(first_doc.split("_")[-1])
    assert fresh_sources[0].get_raw_rows() == first_raw_idx + 1  # type: ignore[attr-defined]
