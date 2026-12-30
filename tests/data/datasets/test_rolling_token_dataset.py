"""Unit tests for RollingTokenDataset."""

from __future__ import annotations

import threading
from collections.abc import Iterable
from pathlib import Path

import pytest
import torch

from helion.core.registry import DATASETS
from helion.data.datasets.rolling_token_dataset import RollingTokenDataset
from helion.data.packing.rolling_producer import RollingProducer


def _source_from_tokens(tokens: list[int]):
    """Return a source callable yielding one comma-separated document of tokens."""

    def _source(_temp_dir: Path) -> Iterable[str]:
        yield ",".join(str(t) for t in tokens)

    return _source


def _encode_csv(doc: str) -> list[int]:
    """Decode comma-separated integer tokens."""
    return [int(tok) for tok in doc.split(",") if tok]


def test_rolling_token_dataset_is_registered() -> None:
    """RollingTokenDataset is registered in DATASETS under 'rolling_token'."""
    assert DATASETS.get("rolling_token") is RollingTokenDataset


def test_bounded_rolling_run_matches_unbounded_across_shard_boundaries(tmp_path: Path) -> None:
    """Bounded producer + on_checkpoint matches an unbounded run batch-for-batch."""
    seq_len = 6
    batch_size = 2
    tokens_per_step = seq_len * batch_size  # 12
    num_steps = 8
    total_tokens = tokens_per_step * num_steps  # 96
    shard_tokens = 10  # Does not divide 12 -> forces batches to cross shard boundaries
    tokens = list(range(100, 100 + total_tokens))

    # 1. Unbounded reference run.
    unbounded_dir = tmp_path / "unbounded"
    unbounded_producer = RollingProducer(
        cache_dir=unbounded_dir,
        budget_gb=0.01,
        shard_tokens=shard_tokens,
        poll_seconds=0.002,
        dtype="uint16",
    )
    unbounded_producer.produce(sources=[_source_from_tokens(tokens)], encode_fn=_encode_csv)
    unbounded_ds = RollingTokenDataset(
        cache_dir=unbounded_dir,
        seq_len=seq_len,
        batch_size=batch_size,
        poll_seconds=0.002,
        dtype="uint16",
    )
    expected_batches = [unbounded_ds.batch(step) for step in range(num_steps)]

    # 2. Bounded rolling run with background producer + checkpoint eviction every step.
    bounded_dir = tmp_path / "bounded"
    budget_bytes = 3 * shard_tokens * 2  # 3 shards max (uint16)
    bounded_producer = RollingProducer(
        cache_dir=bounded_dir,
        budget_gb=budget_bytes / (1024**3),
        shard_tokens=shard_tokens,
        poll_seconds=0.002,
        dtype="uint16",
    )
    bounded_ds = RollingTokenDataset(
        cache_dir=bounded_dir,
        seq_len=seq_len,
        batch_size=batch_size,
        poll_seconds=0.002,
        dtype="uint16",
    )

    errors: list[BaseException] = []

    def _produce() -> None:
        try:
            bounded_producer.produce(sources=[_source_from_tokens(tokens)], encode_fn=_encode_csv)
        except BaseException as exc:  # pragma: no cover - surfaced in main thread
            errors.append(exc)

    thread = threading.Thread(target=_produce, daemon=True)
    thread.start()

    actual_batches: list[torch.Tensor] = []
    for step in range(num_steps):
        actual_batches.append(bounded_ds.batch(step))
        bounded_ds.on_checkpoint(step + 1)

    thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert not errors
    assert bounded_producer.done_path.is_file()
    for step, (actual, expected) in enumerate(zip(actual_batches, expected_batches, strict=True)):
        assert actual.dtype == torch.int64
        assert actual.shape == (batch_size, seq_len)
        assert torch.equal(actual, expected), f"Mismatch at step {step}"


def test_never_evicts_on_read_and_evicts_strictly_at_checkpoint_boundary(tmp_path: Path) -> None:
    """batch() never evicts; on_checkpoint evicts only shards with last_token <= cursor."""
    shard_tokens = 10
    tokens = list(range(30))  # 3 shards: [0, 10), [10, 20), [20, 30)
    producer = RollingProducer(
        cache_dir=tmp_path,
        budget_gb=0.01,
        shard_tokens=shard_tokens,
        poll_seconds=0.002,
        dtype="uint16",
    )
    producer.produce(sources=[_source_from_tokens(tokens)], encode_fn=_encode_csv)

    ds = RollingTokenDataset(
        cache_dir=tmp_path,
        seq_len=6,
        batch_size=2,  # 12 tokens/step
        poll_seconds=0.002,
        dtype="uint16",
    )

    _ = ds.batch(0)  # reads [0, 12)
    assert [e["shard_id"] for e in ds.manifest.ready_entries()] == [0, 1, 2]
    assert (tmp_path / "shard_000000.bin").is_file()

    # next_step=1 -> cursor=12: shard 0 (last_token=10 <= 12) evicted; shard 1 (last_token=20) kept.
    evicted = ds.on_checkpoint(next_step=1)
    assert evicted == 1
    assert [e["shard_id"] for e in ds.manifest.ready_entries()] == [1, 2]
    assert not (tmp_path / "shard_000000.bin").exists()
    assert (tmp_path / "shard_000001.bin").is_file()

    # next_step=2 -> cursor=24: shard 1 (last_token=20 <= 24) evicted; shard 2 (last_token=30) kept.
    evicted = ds.on_checkpoint(next_step=2)
    assert evicted == 1
    assert [e["shard_id"] for e in ds.manifest.ready_entries()] == [2]
    assert not (tmp_path / "shard_000001.bin").exists()
    assert (tmp_path / "shard_000002.bin").is_file()


def test_batch_raises_eof_error_when_producer_done_and_tokens_exhausted(tmp_path: Path) -> None:
    """Reading past available tokens after producer.done raises EOFError."""
    producer = RollingProducer(
        cache_dir=tmp_path,
        budget_gb=0.01,
        shard_tokens=8,
        poll_seconds=0.002,
        dtype="uint16",
    )
    producer.produce(sources=[_source_from_tokens(list(range(10)))], encode_fn=_encode_csv)

    ds = RollingTokenDataset(
        cache_dir=tmp_path,
        seq_len=4,
        batch_size=2,  # 8 tokens/step
        poll_seconds=0.002,
        dtype="uint16",
    )
    assert ds.batch(0).shape == (2, 4)
    with pytest.raises(EOFError, match="Producer finished"):
        ds.batch(1)  # needs tokens [8, 16), only 10 exist


def test_validate_budget_for_checkpoint_raises_or_passes() -> None:
    """validate_budget_for_checkpoint rejects insufficient budgets and accepts sufficient ones."""
    # required = 1000 * 2 + 2 * 500 = 3000
    with pytest.raises(ValueError, match="budget_bytes"):
        RollingTokenDataset.validate_budget_for_checkpoint(
            budget_bytes=3000,
            tokens_per_checkpoint=1000,
            shard_bytes=500,
            min_lookahead_shards=2,
            bytes_per_token=2,
        )

    RollingTokenDataset.validate_budget_for_checkpoint(
        budget_bytes=3001,
        tokens_per_checkpoint=1000,
        shard_bytes=500,
        min_lookahead_shards=2,
        bytes_per_token=2,
    )


def test_in_memory_manifest_cache_avoids_redundant_load_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reading multiple batches across cached ready shards calls load_entries only once."""
    producer = RollingProducer(
        cache_dir=tmp_path,
        budget_gb=0.01,
        shard_tokens=10,
        poll_seconds=0.002,
        dtype="uint16",
    )
    producer.produce(sources=[_source_from_tokens(list(range(30)))], encode_fn=_encode_csv)

    ds = RollingTokenDataset(
        cache_dir=tmp_path,
        seq_len=4,
        batch_size=1,
        poll_seconds=0.002,
        dtype="uint16",
    )

    call_count = 0
    original_load = ds.manifest.load_entries

    def _counting_load() -> list[dict[str, object]]:
        nonlocal call_count
        call_count += 1
        return original_load()

    monkeypatch.setattr(ds.manifest, "load_entries", _counting_load)

    for step in range(7):  # tokens [0, 28) across all 3 shards
        batch = ds.batch(step)
        assert batch.tolist() == [list(range(step * 4, (step + 1) * 4))]

    assert call_count == 1


def test_on_checkpoint_invalidates_evicted_shards_from_cache(tmp_path: Path) -> None:
    """on_checkpoint removes evicted shards from the cache so re-reading raises RuntimeError."""
    producer = RollingProducer(
        cache_dir=tmp_path,
        budget_gb=0.01,
        shard_tokens=10,
        poll_seconds=0.002,
        dtype="uint16",
    )
    producer.produce(sources=[_source_from_tokens(list(range(30)))], encode_fn=_encode_csv)

    ds = RollingTokenDataset(
        cache_dir=tmp_path,
        seq_len=4,
        batch_size=1,
        poll_seconds=0.002,
        dtype="uint16",
    )
    assert ds.batch(0).tolist() == [[0, 1, 2, 3]]
    assert ds.on_checkpoint(next_step=3) == 1  # cursor=12 -> evicts shard 0 [0, 10)

    with pytest.raises(RuntimeError, match="evicted shard 0"):
        ds.batch(0)
