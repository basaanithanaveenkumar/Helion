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
    assert ckpt_loader_state["producer_state"]["phase1_done"] is True

    # Simulate a new machine / wiped rolling cache directory.
    new_dir = tmp_path / "new_cache"
    new_ds = RollingTokenDataset(new_dir, seq_len=5, batch_size=1)
    new_loader = RollingBatchLoader(new_ds, prefetch_batches=0)
    new_loader.load_state_dict(ckpt_loader_state)

    assert new_loader.state_dict()["step"] == 0
    assert (new_dir / "phase1.done").is_file()
    restored = json.loads((new_dir / "interleave_state.json").read_text(encoding="utf-8"))
    assert restored["docs_consumed_by_source"]["s1"] == 6

    # Refilling from the full docs list skips the 6 already-consumed docs and starts at doc 6.
    new_prod = RollingProducer(new_dir, budget_gb=0.1, shard_tokens=16, poll_seconds=0.01)
    new_prod.produce([_simple_source("s1", docs)], lambda s: [int(s) + 1] * 8)
    first_resumed = next(iter(new_loader))
    assert first_resumed["input_ids"][0, 0].item() == 7  # doc "6" -> token ID 7
