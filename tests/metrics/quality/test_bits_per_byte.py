"""Unit tests for BitsPerByte quality metric (docs/specs/llm_pretrain.md §5 M4)."""

import math

import pytest
import torch

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.quality.bits_per_byte import BitsPerByte


def test_bpb_registry_and_empty_or_zero_bytes() -> None:
    """Requirement: M4 METRICS contract — registered as 'bits_per_byte'; 0 bytes returns {}."""
    assert METRICS.get("bits_per_byte") is BitsPerByte
    metric = METRICS.build({"type": "bits_per_byte"})
    assert isinstance(metric, Metric)
    assert metric.compute() == {}

    metric.update({"total_nll": 5.0, "num_bytes": 0})
    assert metric.compute() == {}


def test_bpb_from_total_nll_and_bytes() -> None:
    """Requirement: M4 BitsPerByte — total_nll / (total_bytes * ln(2)) (rel=1e-6)."""
    metric = BitsPerByte()
    metric.update({"total_nll": 10.0 * math.log(2.0), "num_bytes": 5})
    assert metric.compute()["bits_per_byte"] == pytest.approx(2.0, rel=1e-6)


def test_bpb_from_loss_num_tokens_and_tensor_bytes() -> None:
    """Requirement: M4 BitsPerByte — computes NLL from loss * num_tokens and tensor num_bytes."""
    metric = BitsPerByte()
    # Batch 1: NLL = (1.5 * ln2) * 8 = 12 * ln2, bytes = 6 + 6 = 12
    metric.update(
        {
            "loss": torch.tensor(1.5 * math.log(2.0), dtype=torch.float32),
            "num_tokens": 8,
            "num_bytes": torch.tensor([6, 6], dtype=torch.long),
        }
    )
    # Batch 2: NLL = (3.0 * ln2) * 4 = 12 * ln2, bytes = 12 -> total NLL = 24*ln2, bytes = 24
    metric.update(
        {
            "loss": 3.0 * math.log(2.0),
            "num_tokens": 4,
            "num_bytes": 12,
        }
    )
    assert metric.compute()["bits_per_byte"] == pytest.approx(1.0, rel=1e-6)


def test_bpb_reset_clears_accumulators() -> None:
    """Requirement: M4 BitsPerByte — reset clears both NLL and byte totals."""
    metric = BitsPerByte()
    metric.update({"total_nll": 4.0 * math.log(2.0), "num_bytes": 2})
    assert metric.compute()["bits_per_byte"] == pytest.approx(2.0, rel=1e-6)
    metric.reset()
    assert metric.compute() == {}


def test_bpb_end_to_end_with_rolling_batch_loader_num_bytes(tmp_path) -> None:
    """Exact BPB formula sum(L_nats) / (bytes * ln(2)) using RollingBatchLoader num_bytes."""
    from collections.abc import Iterable
    from pathlib import Path

    from helion.data.datasets.rolling_token_dataset import RollingTokenDataset
    from helion.data.loaders.rolling_batch_loader import RollingBatchLoader
    from helion.data.packing.rolling_producer import RollingProducer

    cache_dir = Path(tmp_path)
    tokens = list(range(20))

    def _source(_temp_dir: Path) -> Iterable[str]:
        yield ",".join(str(t) for t in tokens)

    producer = RollingProducer(
        cache_dir=cache_dir,
        budget_gb=0.01,
        shard_tokens=10,
        poll_seconds=0.002,
        dtype="uint16",
    )
    producer.produce(sources=[_source], encode_fn=lambda doc: [int(x) for x in doc.split(",")])

    byte_lut = torch.tensor([(i % 5) + 1 for i in range(32)], dtype=torch.int64)
    dataset = RollingTokenDataset(
        cache_dir=cache_dir,
        seq_len=5,
        batch_size=2,
        poll_seconds=0.002,
        dtype="uint16",
    )
    loader = RollingBatchLoader(dataset, prefetch_batches=0, token_byte_lengths=byte_lut)

    metric = BitsPerByte()
    nll_per_batch = [12.5, 19.25]
    total_bytes = 0
    for batch, nll in zip(loader, nll_per_batch, strict=True):
        total_bytes += int(batch["num_bytes"].sum().item())
        metric.update({"total_nll": nll, "num_bytes": batch["num_bytes"]})

    expected_bpb = sum(nll_per_batch) / (total_bytes * math.log(2.0))
    assert metric.compute()["bits_per_byte"] == pytest.approx(expected_bpb, rel=1e-6)
