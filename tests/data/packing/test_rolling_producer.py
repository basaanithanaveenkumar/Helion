"""Unit tests for RollingProducer."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterable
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
