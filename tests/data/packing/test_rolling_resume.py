"""Integration tests for same-machine and portable (wiped-cache) rolling resume."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import torch

from helion.data.datasets.rolling_token_dataset import RollingTokenDataset
from helion.data.loaders.rolling_batch_loader import RollingBatchLoader
from helion.data.packing.rolling_producer import RollingProducer


def _simple_source(name: str, docs: list[str], weight: float = 1.0):
    def _fn(_tmp: Path) -> Iterable[str]:
        yield from docs

    _fn.source_name = name  # type: ignore[attr-defined]
    _fn.interleave_weight = weight  # type: ignore[attr-defined]
    _fn.interleave_unit_tokens = 8  # type: ignore[attr-defined]
    _fn.total_tokens = None  # type: ignore[attr-defined]
    _fn.on_exhaust = "finish"  # type: ignore[attr-defined]
    _fn.max_repeats = 0  # type: ignore[attr-defined]
    _fn.report_every_tokens = 10_000  # type: ignore[attr-defined]
    return _fn


def test_same_machine_rolling_resume_matches_exact_next_batch(tmp_path: Path) -> None:
    """Restoring loader state on the same cache dir yields the exact next token batch."""
    cache_dir = tmp_path / "rolling"
    docs = [f"doc-{i}" for i in range(40)]
    producer = RollingProducer(cache_dir, budget_gb=0.1, shard_tokens=32, poll_seconds=0.01)
    producer.produce(
        [_simple_source("s1", docs)], lambda s: [int(s.split("-")[1]) + 1] * 8, eos_id=0
    )

    ds = RollingTokenDataset(cache_dir, seq_len=9, batch_size=2)
    loader = RollingBatchLoader(ds, prefetch_batches=0)
    it = iter(loader)
    next(it)
    next(it)
    saved = loader.state_dict()
    expected_next = next(it)

    assert saved["step"] == 2
    assert "interleave_state.json" in saved["producer_state"]

    ds2 = RollingTokenDataset(cache_dir, seq_len=9, batch_size=2)
    loader2 = RollingBatchLoader(ds2, prefetch_batches=0)
    loader2.load_state_dict(saved)
    resumed_next = next(iter(loader2))

    assert torch.equal(resumed_next["input_ids"], expected_next["input_ids"])
    assert torch.equal(resumed_next["labels"], expected_next["labels"])


def test_portable_resume_restores_producer_state_and_rebases_step(tmp_path: Path) -> None:
    """Resuming into a wiped/new cache dir restores interleave offsets and sets _step=0."""
    orig_dir = tmp_path / "orig_cache"
    docs = [f"{i}" for i in range(12)]
    orig_prod = RollingProducer(orig_dir, budget_gb=0.1, shard_tokens=16, poll_seconds=0.01)
    orig_prod.produce([_simple_source("s1", docs[:6])], lambda s: [int(s) + 1] * 8)
    (orig_dir / "phase1.done").write_text("done\n", encoding="utf-8")

    orig_ds = RollingTokenDataset(orig_dir, seq_len=5, batch_size=1)
    orig_loader = RollingBatchLoader(orig_ds, prefetch_batches=0)
    it = iter(orig_loader)
    next(it)
    next(it)
    ckpt_loader_state = orig_loader.state_dict()
    assert ckpt_loader_state["step"] == 2
    assert ckpt_loader_state["producer_state"]["consumer_accurate"] is True
    # Phase 1 shard must NOT leak phase1_done even if phase1.done exists on disk.
    assert "phase1_done" not in ckpt_loader_state["producer_state"]

    # Simulate a new machine / wiped rolling cache directory.
    new_dir = tmp_path / "new_cache"
    new_ds = RollingTokenDataset(new_dir, seq_len=5, batch_size=1)
    new_loader = RollingBatchLoader(new_ds, prefetch_batches=0)
    new_loader.load_state_dict(ckpt_loader_state)

    assert new_loader.state_dict()["step"] == 0
    assert not (new_dir / "phase1.done").exists()
    restored = json.loads((new_dir / "interleave_state.json").read_text(encoding="utf-8"))
    # Consumer stopped at step=2 (token_pos=10, inside shard 0 [0, 16) -> 2 docs consumed).
    assert restored["docs_consumed_by_source"]["s1"] == 2
    assert restored["emitted_total"] == 16

    # Refilling skips only the 2 shard-0 docs and resumes at doc 2 (docs 2..5 are NOT skipped).
    new_prod = RollingProducer(new_dir, budget_gb=0.1, shard_tokens=16, poll_seconds=0.01)
    new_prod.produce([_simple_source("s1", docs)], lambda s: [int(s) + 1] * 8)
    first_resumed = next(iter(new_loader))
    assert first_resumed["input_ids"][0, 0].item() == 3  # doc "2" -> token ID 3


def test_export_producer_state_selects_per_shard_snapshot_and_disk_fallback(
    tmp_path: Path,
) -> None:
    """Spec 2.13: export_producer_state selects per-shard snapshots by step or disk fallback."""
    cache_dir = tmp_path / "per_shard"
    docs = [f"{i}" for i in range(8)]
    prod = RollingProducer(cache_dir, budget_gb=0.1, shard_tokens=16, poll_seconds=0.01)
    prod.produce([_simple_source("s1", docs)], lambda s: [int(s) + 1] * 8)

    # Mark disk interleave_state.json so step=None disk fallback is distinguishable from shards.
    disk_path = cache_dir / "interleave_state.json"
    disk_state = json.loads(disk_path.read_text(encoding="utf-8"))
    disk_state["from_disk"] = True
    disk_path.write_text(json.dumps(disk_state), encoding="utf-8")

    ds = RollingTokenDataset(cache_dir, seq_len=5, batch_size=1)
    # Shards: s0=[0,16) 2 docs, s1=[16,32) 4 docs, s2=[32,48) 6 docs, s3=[48,64) 8 docs.
    state_zero = ds.export_producer_state(step=0)
    assert state_zero["consumer_accurate"] is True
    snap_zero = state_zero["interleave_state.json"]
    assert snap_zero["docs_consumed_by_source"]["s1"] == 2
    assert snap_zero["emitted_total"] == 16
    assert "from_disk" not in snap_zero

    snap_mid_s0 = ds.export_producer_state(step=2)["interleave_state.json"]  # token_pos=10
    assert snap_mid_s0["docs_consumed_by_source"]["s1"] == 2
    assert snap_mid_s0["emitted_total"] == 16

    snap_mid_s1 = ds.export_producer_state(step=4)["interleave_state.json"]  # token_pos=20
    assert snap_mid_s1["docs_consumed_by_source"]["s1"] == 4
    assert snap_mid_s1["emitted_total"] == 32

    snap_s2 = ds.export_producer_state(step=7)["interleave_state.json"]  # token_pos=35
    assert snap_s2["docs_consumed_by_source"]["s1"] == 6
    assert snap_s2["emitted_total"] == 48

    state_disk = ds.export_producer_state(step=None)
    assert "consumer_accurate" not in state_disk
    snap_disk = state_disk["interleave_state.json"]
    assert snap_disk["docs_consumed_by_source"]["s1"] == 8
    assert snap_disk["from_disk"] is True


def test_rolling_producer_fast_skip_pushdown_avoids_double_skip(tmp_path: Path) -> None:
    """Spec 2.13: supports_fast_skip=True passes skip_docs directly without islice double-skip."""
    cache_dir = tmp_path / "fast_skip"
    cache_dir.mkdir()
    (cache_dir / "interleave_state.json").write_text(
        json.dumps(
            {
                "emitted_total": 24,
                "emitted_by_source": {"fast_src": 24},
                "repeats_by_source": {"fast_src": 0},
                "docs_consumed_by_source": {"fast_src": 3},
                "seed": 42,
            }
        ),
        encoding="utf-8",
    )

    docs = [f"{i}" for i in range(6)]
    seen_skips: list[int] = []

    def _fast_source(_tmp: Path, skip_docs: int = 0) -> Iterable[str]:
        seen_skips.append(skip_docs)
        yield from docs[skip_docs:]

    _fast_source.source_name = "fast_src"  # type: ignore[attr-defined]
    _fast_source.interleave_weight = 1.0  # type: ignore[attr-defined]
    _fast_source.interleave_unit_tokens = 8  # type: ignore[attr-defined]
    _fast_source.total_tokens = None  # type: ignore[attr-defined]
    _fast_source.on_exhaust = "finish"  # type: ignore[attr-defined]
    _fast_source.max_repeats = 0  # type: ignore[attr-defined]
    _fast_source.report_every_tokens = 10_000  # type: ignore[attr-defined]
    _fast_source.supports_fast_skip = True  # type: ignore[attr-defined]

    prod = RollingProducer(cache_dir, budget_gb=0.1, shard_tokens=16, poll_seconds=0.01)
    shards_written = prod.produce([_fast_source], lambda s: [int(s) + 1] * 8)

    assert seen_skips == [3]
    assert shards_written == 2  # 3 remaining docs * 8 tokens = 24 tokens -> 16 + 8
    ds = RollingTokenDataset(cache_dir, seq_len=8, batch_size=1)
    assert ds.batch(0).tolist() == [[4] * 8]  # doc "3" -> token ID 4 (not double-skipped)
    assert ds.batch(1).tolist() == [[5] * 8]  # doc "4"
    assert ds.batch(2).tolist() == [[6] * 8]  # doc "5"
    final_state = json.loads((cache_dir / "interleave_state.json").read_text(encoding="utf-8"))
    assert final_state["docs_consumed_by_source"]["fast_src"] == 6


def test_export_producer_state_gates_phase1_done_to_cooldown_and_disk_fallback(
    tmp_path: Path,
) -> None:
    """Spec 2.13: phase1_done is exported on cooldown shards and step=None, not Phase 1 shards."""
    cache_dir = tmp_path / "two_phase"
    prod = RollingProducer(cache_dir, budget_gb=0.1, shard_tokens=16, poll_seconds=0.01)

    p1_src = _simple_source("p1", ["0", "1"])
    prod.produce([p1_src], lambda s: [int(s) + 1] * 8)
    (cache_dir / "phase1.done").write_text("done\n", encoding="utf-8")

    p2_src = _simple_source("p2", ["2", "3"])
    p2_src.state_filename = "interleave_state_cooldown.json"  # type: ignore[attr-defined]
    prod.produce([p2_src], lambda s: [int(s) + 1] * 8)

    ds = RollingTokenDataset(cache_dir, seq_len=8, batch_size=1)
    # step=0 (token_pos=0) is in Phase 1 shard 0 [0, 16) -> no phase1_done.
    p1_state = ds.export_producer_state(step=0)
    assert "interleave_state.json" in p1_state
    assert "phase1_done" not in p1_state

    # step=2 (token_pos=16) is in Phase 2 cooldown shard 1 [16, 32) -> phase1_done=True.
    p2_state = ds.export_producer_state(step=2)
    assert "interleave_state_cooldown.json" in p2_state
    assert p2_state["phase1_done"] is True

    # step=None disk fallback includes phase1_done=True and both interleave state files.
    disk_state = ds.export_producer_state(step=None)
    assert disk_state["phase1_done"] is True
    assert "interleave_state.json" in disk_state
    assert "interleave_state_cooldown.json" in disk_state


def test_rolling_producer_tracks_raw_rows_and_uses_exact_raw_skip_on_resume(
    tmp_path: Path,
) -> None:
    """Spec 2.13: producer persists raw_rows_by_source via get_raw_rows() and resumes with it."""
    def _make_filtered_source(
        name: str, total_raw: int, seen_skips: list[int]
    ):
        raw_rows = [0]

        def _src(_tmp: Path, skip_docs: int = 0) -> Iterable[str]:
            seen_skips.append(skip_docs)
            raw_rows[0] = skip_docs
            for raw_idx in range(skip_docs, total_raw):
                raw_rows[0] = raw_idx + 1
                if raw_idx % 2 == 1:
                    yield str(raw_idx)

        _src.source_name = name  # type: ignore[attr-defined]
        _src.interleave_weight = 1.0  # type: ignore[attr-defined]
        _src.interleave_unit_tokens = 8  # type: ignore[attr-defined]
        _src.total_tokens = None  # type: ignore[attr-defined]
        _src.on_exhaust = "finish"  # type: ignore[attr-defined]
        _src.max_repeats = 0  # type: ignore[attr-defined]
        _src.report_every_tokens = 10_000  # type: ignore[attr-defined]
        _src.supports_fast_skip = True  # type: ignore[attr-defined]
        _src.has_filters = True  # type: ignore[attr-defined]
        _src.get_raw_rows = lambda: raw_rows[0]  # type: ignore[attr-defined]
        return _src

    # Part 1: fresh produce persists raw_rows_by_source (8 raw rows -> 4 yielded docs).
    cache_dir = tmp_path / "track_raw"
    skips_first: list[int] = []
    prod = RollingProducer(cache_dir, budget_gb=0.1, shard_tokens=16, poll_seconds=0.01)
    prod.produce([_make_filtered_source("filt", 8, skips_first)], lambda s: [int(s) + 1] * 8)

    state = json.loads((cache_dir / "interleave_state.json").read_text(encoding="utf-8"))
    assert state["docs_consumed_by_source"]["filt"] == 4
    assert state["raw_rows_by_source"]["filt"] == 8
    entries = prod.manifest.load_entries()
    assert all("raw_rows_by_source" in e["interleave_state"] for e in entries)
    assert entries[-1]["interleave_state"]["raw_rows_by_source"]["filt"] == 8

    # Part 2: resuming with raw_rows_by_source=4 (docs_consumed=2) fast-skips exact 4 raw rows.
    resume_dir = tmp_path / "resume_raw"
    resume_dir.mkdir()
    (resume_dir / "interleave_state.json").write_text(
        json.dumps(
            {
                "emitted_total": 16,
                "emitted_by_source": {"filt": 16},
                "repeats_by_source": {"filt": 0},
                "docs_consumed_by_source": {"filt": 2},
                "raw_rows_by_source": {"filt": 4},
                "seed": 42,
            }
        ),
        encoding="utf-8",
    )
    skips_resume: list[int] = []
    prod2 = RollingProducer(resume_dir, budget_gb=0.1, shard_tokens=16, poll_seconds=0.01)
    prod2.produce([_make_filtered_source("filt", 8, skips_resume)], lambda s: [int(s) + 1] * 8)

    assert skips_resume == [4]
    ds2 = RollingTokenDataset(resume_dir, seq_len=8, batch_size=1)
    assert ds2.batch(0).tolist() == [[6] * 8]  # raw row 5 -> token ID 6
    assert ds2.batch(1).tolist() == [[8] * 8]  # raw row 7 -> token ID 8
    final = json.loads((resume_dir / "interleave_state.json").read_text(encoding="utf-8"))
    assert final["docs_consumed_by_source"]["filt"] == 4
    assert final["raw_rows_by_source"]["filt"] == 8


def test_rolling_producer_legacy_filtered_small_skip_falls_back_to_islice(
    tmp_path: Path,
) -> None:
    """Spec 2.13: legacy filtered source (skip_docs <= 2000, no raw_rows) uses islice fallback."""
    cache_dir = tmp_path / "legacy_filtered"
    cache_dir.mkdir()
    (cache_dir / "interleave_state.json").write_text(
        json.dumps(
            {
                "emitted_total": 16,
                "emitted_by_source": {"legacy_filt": 16},
                "repeats_by_source": {"legacy_filt": 0},
                "docs_consumed_by_source": {"legacy_filt": 2},
                "seed": 42,
            }
        ),
        encoding="utf-8",
    )

    seen_skips: list[int] = []

    def _legacy_filtered(_tmp: Path, skip_docs: int = 0) -> Iterable[str]:
        seen_skips.append(skip_docs)
        for raw_idx in range(skip_docs, 8):
            if raw_idx % 2 == 1:
                yield str(raw_idx)

    _legacy_filtered.source_name = "legacy_filt"  # type: ignore[attr-defined]
    _legacy_filtered.interleave_weight = 1.0  # type: ignore[attr-defined]
    _legacy_filtered.interleave_unit_tokens = 8  # type: ignore[attr-defined]
    _legacy_filtered.total_tokens = None  # type: ignore[attr-defined]
    _legacy_filtered.on_exhaust = "finish"  # type: ignore[attr-defined]
    _legacy_filtered.max_repeats = 0  # type: ignore[attr-defined]
    _legacy_filtered.report_every_tokens = 10_000  # type: ignore[attr-defined]
    _legacy_filtered.supports_fast_skip = True  # type: ignore[attr-defined]
    _legacy_filtered.has_filters = True  # type: ignore[attr-defined]

    prod = RollingProducer(cache_dir, budget_gb=0.1, shard_tokens=16, poll_seconds=0.01)
    prod.produce([_legacy_filtered], lambda s: [int(s) + 1] * 8)

    # Must NOT fast-skip via skip_docs=2; instead called with default 0 and sliced via islice.
    assert seen_skips == [0]
    ds = RollingTokenDataset(cache_dir, seq_len=8, batch_size=1)
    assert ds.batch(0).tolist() == [[6] * 8]  # 3rd post-filter doc (raw row 5)
    assert ds.batch(1).tolist() == [[8] * 8]  # 4th post-filter doc (raw row 7)
