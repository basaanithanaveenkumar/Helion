"""Unit tests for RollingProducer."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pytest

from helion.data.packing.rolling_manifest import RollingManifest
from helion.data.packing.rolling_producer import RollingProducer


def _make_source(docs: list[str]):
    """Return a source callable that writes a scratch file into temp_dir and yields docs."""

    def _source(temp_dir: Path) -> Iterable[str]:
        (temp_dir / "scratch.txt").write_text("tmp", encoding="utf-8")
        yield from docs

    return _source


def _encode_csv(doc: str) -> list[int]:
    """Parse comma-separated integers as token IDs."""
    return [int(tok) for tok in doc.split(",") if tok]


def test_produce_writes_atomic_shards_sha256_done_and_cleans_tmp(tmp_path: Path) -> None:
    """Producer writes shard_NNNNNN.bin, SHA-256 entries, producer.done, and removes _tmp."""
    producer = RollingProducer(
        cache_dir=tmp_path,
        budget_gb=0.01,
        shard_tokens=4,
        poll_seconds=0.005,
        dtype="uint16",
    )
    docs = ["1,2,3", "4,5,6,7", "8,9"]
    written = producer.produce(sources=[_make_source(docs)], encode_fn=_encode_csv, eos_id=0)

    assert written == 3
    assert producer.done_path.is_file()
    assert not (tmp_path / "_tmp").exists()
    assert list(tmp_path.glob("*.tmp")) == []

    entries = producer.manifest.ready_entries()
    assert len(entries) == 3
    assert [e["file"] for e in entries] == [
        "shard_000000.bin",
        "shard_000001.bin",
        "shard_000002.bin",
    ]
    assert [e["num_tokens"] for e in entries] == [4, 4, 4]
    assert [e["first_token"] for e in entries] == [0, 4, 8]
    assert [e["last_token"] for e in entries] == [4, 8, 12]

    recovered: list[int] = []
    for entry in entries:
        shard_path = tmp_path / str(entry["file"])
        assert shard_path.is_file()
        assert entry["sha256"] == RollingManifest.compute_sha256(shard_path)
        recovered.extend(np.fromfile(shard_path, dtype=np.uint16).tolist())
    assert recovered == [1, 2, 3, 0, 4, 5, 6, 7, 0, 8, 9, 0]


def test_produce_respects_tight_budget_and_waits_for_eviction(tmp_path: Path) -> None:
    """Producer pauses when budget is full and resumes only after mark_evicted frees space."""
    shard_tokens = 16
    bytes_per_shard = shard_tokens * 2  # uint16
    budget_bytes = 2 * bytes_per_shard
    budget_gb = budget_bytes / (1024**3)

    producer = RollingProducer(
        cache_dir=tmp_path,
        budget_gb=budget_gb,
        shard_tokens=shard_tokens,
        poll_seconds=0.005,
        dtype="uint16",
    )
    assert producer.budget_bytes == budget_bytes

    # 4 full shards of 16 tokens each = 64 tokens total.
    docs = [",".join(str(i) for i in range(64))]
    max_observed_bytes = 0
    errors: list[BaseException] = []

    def _run() -> None:
        try:
            producer.produce(sources=[_make_source(docs)], encode_fn=_encode_csv)
        except BaseException as exc:  # pragma: no cover - surfaced in main thread
            errors.append(exc)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    # Wait until the producer fills the 2-shard budget and blocks on shard 2.
    deadline = time.monotonic() + 5.0
    while len(producer.manifest.ready_entries()) < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert len(producer.manifest.ready_entries()) == 2
    assert not producer.done_path.is_file()
    max_observed_bytes = max(max_observed_bytes, producer.manifest.total_ready_bytes())

    # Evict shards one by one so the producer can finish without ever exceeding budget_bytes.
    evicted_ids: set[int] = set()
    deadline = time.monotonic() + 5.0
    while thread.is_alive() and time.monotonic() < deadline:
        max_observed_bytes = max(max_observed_bytes, producer.manifest.total_ready_bytes())
        for entry in producer.manifest.ready_entries():
            sid = int(entry["shard_id"])
            if sid not in evicted_ids:
                (tmp_path / str(entry["file"])).unlink(missing_ok=True)
                producer.manifest.mark_evicted(sid)
                evicted_ids.add(sid)
                break
        time.sleep(0.005)

    thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert not errors
    assert producer.done_path.is_file()
    assert max_observed_bytes <= budget_bytes
    assert len(producer.manifest.load_entries()) == 4


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"budget_gb": 0.0}, "budget_gb"),
        ({"budget_gb": -1.0}, "budget_gb"),
        ({"shard_tokens": 1}, "shard_tokens"),
        ({"dtype": "float32"}, "dtype"),
        ({"poll_seconds": -0.1}, "poll_seconds"),
    ],
)
def test_producer_rejects_invalid_arguments(
    tmp_path: Path, kwargs: dict[str, object], match: str
) -> None:
    """RollingProducer validates budget_gb, shard_tokens, dtype, and poll_seconds."""
    with pytest.raises(ValueError, match=match):
        RollingProducer(cache_dir=tmp_path, **kwargs)  # type: ignore[arg-type]


def _encode_csv_batch(docs: Sequence[str]) -> list[list[int]]:
    """Batch-decode comma-separated integer token documents."""
    return [_encode_csv(doc) for doc in docs]


def test_produce_encode_batch_fn_matches_single_encode_fn_bit_for_bit(tmp_path: Path) -> None:
    """encode_batch_fn produces identical shard .bin bytes and SHA-256 digests as encode_fn."""
    docs = [f"{i + 1},{i + 2},{i + 3}" for i in range(40)]
    single_dir = tmp_path / "single"
    batch_dir = tmp_path / "batch"

    p_single = RollingProducer(
        cache_dir=single_dir, budget_gb=0.01, shard_tokens=16, poll_seconds=0.005, dtype="uint16"
    )
    p_batch = RollingProducer(
        cache_dir=batch_dir, budget_gb=0.01, shard_tokens=16, poll_seconds=0.005, dtype="uint16"
    )

    written_single = p_single.produce(sources=[_make_source(docs)], encode_fn=_encode_csv, eos_id=0)
    written_batch = p_batch.produce(
        sources=[_make_source(docs)],
        encode_fn=_encode_csv,
        eos_id=0,
        encode_batch_fn=_encode_csv_batch,
    )
    assert written_batch == written_single

    entries_single = p_single.manifest.ready_entries()
    entries_batch = p_batch.manifest.ready_entries()
    assert len(entries_batch) == len(entries_single)
    for es, eb in zip(entries_single, entries_batch, strict=True):
        assert eb["file"] == es["file"]
        assert eb["num_tokens"] == es["num_tokens"]
        assert eb["sha256"] == es["sha256"]
        assert (batch_dir / str(eb["file"])).read_bytes() == (
            single_dir / str(es["file"])
        ).read_bytes()


@pytest.mark.parametrize("bad_doc", ["-1,2,3,4", "1,2,65536,4"])
def test_flush_shard_rejects_out_of_range_token_ids(tmp_path: Path, bad_doc: str) -> None:
    """Negative or > max_token_id token IDs raise ValueError in _flush_shard."""
    producer = RollingProducer(
        cache_dir=tmp_path, budget_gb=0.01, shard_tokens=4, poll_seconds=0.005, dtype="uint16"
    )
    with pytest.raises(ValueError, match="out of range"):
        producer.produce(sources=[_make_source([bad_doc])], encode_fn=_encode_csv)


@pytest.mark.parametrize("bad_eos", [-1, 65536])
def test_produce_rejects_out_of_range_eos_id(tmp_path: Path, bad_eos: int) -> None:
    """Out-of-range eos_id raises ValueError in produce()."""
    producer = RollingProducer(
        cache_dir=tmp_path, budget_gb=0.01, shard_tokens=4, poll_seconds=0.005, dtype="uint16"
    )
    with pytest.raises(ValueError, match="EOS token"):
        producer.produce(sources=[_make_source(["1,2,3"])], encode_fn=_encode_csv, eos_id=bad_eos)


def test_interleaved_parallel_prefetch_ratios_docs_consumed_and_max_tokens(tmp_path: Path) -> None:
    """Interleaved prefetch matches ratios/docs_consumed across encode modes; max_tokens caps."""

    def _make_interleaved_source(name: str, weight: float, base: int):
        docs = [f"{base + i},{base + i + 1},{base + i + 2},{base + i + 3}" for i in range(0, 64, 4)]

        def _src(_temp_dir: Path) -> Iterable[str]:
            yield from docs

        _src.source_name = name  # type: ignore[attr-defined]
        _src.interleave_weight = weight  # type: ignore[attr-defined]
        _src.interleave_unit_tokens = 4  # type: ignore[attr-defined]
        _src.total_tokens = 32  # type: ignore[attr-defined]
        _src.on_exhaust = "error"  # type: ignore[attr-defined]
        return _src

    dir_single = tmp_path / "interleave_single"
    dir_batch = tmp_path / "interleave_batch"
    p_single = RollingProducer(
        cache_dir=dir_single, budget_gb=0.01, shard_tokens=8, poll_seconds=0.005, dtype="uint16"
    )
    p_batch = RollingProducer(
        cache_dir=dir_batch, budget_gb=0.01, shard_tokens=8, poll_seconds=0.005, dtype="uint16"
    )

    p_single.produce(
        sources=[
            _make_interleaved_source("src_a", 0.75, 100),
            _make_interleaved_source("src_b", 0.25, 200),
        ],
        encode_fn=_encode_csv,
    )
    p_batch.produce(
        sources=[
            _make_interleaved_source("src_a", 0.75, 100),
            _make_interleaved_source("src_b", 0.25, 200),
        ],
        encode_fn=_encode_csv,
        encode_batch_fn=_encode_csv_batch,
    )

    state_single = json.loads((dir_single / "interleave_state.json").read_text(encoding="utf-8"))
    state_batch = json.loads((dir_batch / "interleave_state.json").read_text(encoding="utf-8"))
    assert state_single["emitted_total"] == 32
    assert state_single["emitted_by_source"] == {"src_a": 24, "src_b": 8}
    assert state_batch == state_single

    for es, eb in zip(
        p_single.manifest.ready_entries(), p_batch.manifest.ready_entries(), strict=True
    ):
        assert (dir_batch / str(eb["file"])).read_bytes() == (
            dir_single / str(es["file"])
        ).read_bytes()

    # Verify _stream_source respects max_tokens cap.
    cap_dir = tmp_path / "capped"
    capped_src = _make_source(["1,2,3,4,5", "6,7,8,9,10", "11,12,13,14,15"])
    capped_src.max_tokens = 7  # type: ignore[attr-defined]
    p_cap = RollingProducer(
        cache_dir=cap_dir, budget_gb=0.01, shard_tokens=4, poll_seconds=0.005, dtype="uint16"
    )
    p_cap.produce(sources=[capped_src], encode_fn=_encode_csv)
    cap_entries = p_cap.manifest.ready_entries()
    assert sum(int(e["num_tokens"]) for e in cap_entries) == 7
