"""Unit tests for RollingBatchLoader."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pytest
import torch

from helion.core.registry import LOADERS
from helion.data.datasets.rolling_token_dataset import RollingTokenDataset
from helion.data.loaders.rolling_batch_loader import RollingBatchLoader
from helion.data.packing.rolling_producer import RollingProducer


def _produce_tokens(cache_dir: Path, tokens: list[int], shard_tokens: int) -> None:
    """Write ``tokens`` into rolling shards under ``cache_dir``."""

    def _source(_temp_dir: Path) -> Iterable[str]:
        yield ",".join(str(t) for t in tokens)

    producer = RollingProducer(
        cache_dir=cache_dir,
        budget_gb=0.01,
        shard_tokens=shard_tokens,
        poll_seconds=0.002,
        dtype="uint16",
    )
    producer.produce(sources=[_source], encode_fn=lambda doc: [int(x) for x in doc.split(",")])


def test_rolling_batch_loader_is_registered() -> None:
    """RollingBatchLoader is registered in LOADERS under 'rolling_batch_loader'."""
    assert LOADERS.get("rolling_batch_loader") is RollingBatchLoader


def test_yields_shifted_input_ids_and_labels_and_stops_at_eof(tmp_path: Path) -> None:
    """Loader yields (B, T) shifted pairs from (B, T + 1) windows and stops at EOF."""
    target_seq_len = 4
    batch_size = 2
    # Each step reads batch_size * (target_seq_len + 1) = 10 tokens.
    tokens = list(range(20))  # Exactly 2 full steps.
    _produce_tokens(tmp_path, tokens, shard_tokens=8)

    dataset = RollingTokenDataset(
        cache_dir=tmp_path,
        seq_len=target_seq_len + 1,
        batch_size=batch_size,
        poll_seconds=0.002,
        dtype="uint16",
    )
    loader = RollingBatchLoader(dataset)
    batches = list(loader)

    assert len(batches) == 2
    assert set(batches[0].keys()) == {"input_ids", "labels"}
    assert batches[0]["input_ids"].shape == (batch_size, target_seq_len)
    assert batches[0]["labels"].shape == (batch_size, target_seq_len)

    expected_input_0 = torch.tensor([[0, 1, 2, 3], [5, 6, 7, 8]], dtype=torch.int64)
    expected_label_0 = torch.tensor([[1, 2, 3, 4], [6, 7, 8, 9]], dtype=torch.int64)
    assert torch.equal(batches[0]["input_ids"], expected_input_0)
    assert torch.equal(batches[0]["labels"], expected_label_0)

    # Reading never evicts shards on its own.
    assert len(dataset.manifest.ready_entries()) == 3


def test_eviction_happens_only_on_checkpoint_and_state_resumes(tmp_path: Path) -> None:
    """on_checkpoint delegates eviction to RollingTokenDataset; state_dict resumes step."""
    # shard_tokens=10, step consumes 2 * 5 = 10 tokens per step -> 1 shard per step.
    _produce_tokens(tmp_path, list(range(30)), shard_tokens=10)
    dataset = RollingTokenDataset(
        cache_dir=tmp_path,
        seq_len=5,
        batch_size=2,
        poll_seconds=0.002,
        dtype="uint16",
    )
    loader = RollingBatchLoader(dataset)
    it = iter(loader)
    _ = next(it)

    assert loader.state_dict() == {"epoch": 0, "step": 1}
    assert len(dataset.manifest.ready_entries()) == 3

    evicted = loader.on_checkpoint(next_step=1)
    assert evicted == 1
    assert [e["shard_id"] for e in dataset.manifest.ready_entries()] == [1, 2]

    resumed = RollingBatchLoader(dataset)
    resumed.load_state_dict(loader.state_dict())
    next_batch = next(iter(resumed))
    expected = torch.tensor([[10, 11, 12, 13], [15, 16, 17, 18]], dtype=torch.int64)
    assert torch.equal(next_batch["input_ids"], expected)
    with pytest.raises(ValueError, match="epoch"):
        resumed.set_epoch(-1)


@pytest.mark.parametrize("prefetch_batches", [0, 2])
def test_rolling_batch_loader_emits_num_bytes_when_lut_provided(
    tmp_path: Path,
    prefetch_batches: int,
) -> None:
    """Loader emits (B,) num_bytes matching byte_lut[labels] in sync and async modes."""
    target_seq_len = 4
    batch_size = 2
    tokens = list(range(20))
    _produce_tokens(tmp_path, tokens, shard_tokens=8)

    byte_lut = torch.tensor([(i % 7) + 1 for i in range(32)], dtype=torch.int64)
    dataset = RollingTokenDataset(
        cache_dir=tmp_path,
        seq_len=target_seq_len + 1,
        batch_size=batch_size,
        poll_seconds=0.002,
        dtype="uint16",
    )
    loader = RollingBatchLoader(
        dataset,
        prefetch_batches=prefetch_batches,
        token_byte_lengths=byte_lut,
    )
    batches = list(loader)
    assert len(batches) == 2
    for batch in batches:
        assert "num_bytes" in batch
        assert batch["num_bytes"].shape == (batch_size,)
        expected_bytes = byte_lut[batch["labels"]].sum(dim=-1)
        assert torch.equal(batch["num_bytes"], expected_bytes)


def test_rolling_batch_loader_omits_num_bytes_by_default_and_handles_negative_labels(
    tmp_path: Path,
) -> None:
    """Default token_byte_lengths=None omits num_bytes; negative labels contribute 0 bytes."""
    _produce_tokens(tmp_path, list(range(10)), shard_tokens=10)
    dataset = RollingTokenDataset(
        cache_dir=tmp_path,
        seq_len=5,
        batch_size=2,
        poll_seconds=0.002,
        dtype="uint16",
    )
    default_batch = next(iter(RollingBatchLoader(dataset)))
    assert "num_bytes" not in default_batch

    class _NegativeLabelDataset:
        seq_len = 5
        stall_s = 0.0

        def batch(self, step: int) -> torch.Tensor:
            if step == 0:
                return torch.tensor([[1, 2, -100, 3, -1], [4, -100, 5, 6, 7]], dtype=torch.int64)
            raise EOFError

    byte_lut = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int64)
    loader = RollingBatchLoader(
        _NegativeLabelDataset(),  # type: ignore[arg-type]
        prefetch_batches=0,
        token_byte_lengths=byte_lut,
    )
    batch = next(iter(loader))
    assert batch["num_bytes"].shape == (2,)
    # Row 0 labels: [2, -100, 3, -1] -> 2 + 0 + 3 + 0 = 5
    # Row 1 labels: [-100, 5, 6, 7] -> 0 + 5 + 6 + 7 = 18
    assert torch.equal(batch["num_bytes"], torch.tensor([5, 18], dtype=batch["num_bytes"].dtype))
