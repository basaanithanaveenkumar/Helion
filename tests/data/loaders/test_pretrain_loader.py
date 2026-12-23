"""Unit tests for Helion's deterministic, resumable, distributed PretrainLoader."""

import pytest
import torch
from torch import Tensor
from torch.utils.data import Dataset

from helion.core.registry import LOADERS
from helion.data.loaders.pretrain_loader import PretrainLoader


class _SyntheticWindowDataset(Dataset[dict[str, Tensor]]):
    """Deterministic synthetic window dataset where sample i is uniquely identifiable."""

    def __init__(self, num_windows: int = 16, seq_len: int = 6) -> None:
        self.num_windows = num_windows
        self.seq_len = seq_len

    def __len__(self) -> int:
        return self.num_windows

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        if index < 0 or index >= self.num_windows:
            raise IndexError(index)
        base = torch.arange(self.seq_len, dtype=torch.int64) + index * 100
        return {
            "input_ids": base,
            "labels": base + 1,
            "loss_mask": torch.ones(self.seq_len, dtype=torch.float32),
            "domain_id": torch.tensor(index % 3, dtype=torch.int64),
            "num_bytes": torch.tensor(32 + index, dtype=torch.int64),
        }


def test_pretrain_loader_registered_in_loaders_registry() -> None:
    """Spec §5 (PretrainLoader): PretrainLoader is registered in LOADERS as 'pretrain'."""
    assert "pretrain" in LOADERS
    assert LOADERS.get("pretrain") is PretrainLoader


def test_deterministic_shuffling_epoch_switching_and_wait_times() -> None:
    """Spec §5 (PretrainLoader): seeded epoch shuffle is deterministic and tracks wait time."""
    ds = _SyntheticWindowDataset(num_windows=12, seq_len=5)
    loader_a = PretrainLoader(ds, batch_size=3, seed=42, shuffle=True, drop_last=True)
    loader_b = PretrainLoader(ds, batch_size=3, seed=42, shuffle=True, drop_last=True)

    assert len(loader_a) == 4
    batches_a = list(loader_a)
    batches_b = list(loader_b)
    assert len(batches_a) == 4

    for ba, bb in zip(batches_a, batches_b, strict=True):
        assert ba["input_ids"].shape == (3, 5)
        assert ba["domain_id"].shape == (3,)
        assert torch.equal(ba["input_ids"], bb["input_ids"])

    assert isinstance(loader_a.last_wait_seconds, float)
    assert isinstance(loader_a.total_wait_seconds, float)
    assert loader_a.last_wait_seconds >= 0.0
    assert loader_a.total_wait_seconds >= 0.0

    # Epoch 1 produces a different deterministic shuffle than epoch 0.
    loader_a.set_epoch(1)
    epoch1_first = list(loader_a)
    loader_b.set_epoch(1)
    epoch1_second = list(loader_b)
    for b1, b2 in zip(epoch1_first, epoch1_second, strict=True):
        assert torch.equal(b1["input_ids"], b2["input_ids"])

    flat_e0 = torch.cat([b["input_ids"][:, 0] for b in batches_a])
    flat_e1 = torch.cat([b["input_ids"][:, 0] for b in epoch1_first])
    assert not torch.equal(flat_e0, flat_e1)


def test_exact_mid_epoch_resume_via_state_dict() -> None:
    """Spec §5 (PretrainLoader): state_dict/load_state_dict resumes exact remaining batches."""
    ds = _SyntheticWindowDataset(num_windows=20, seq_len=4)

    ref_loader = PretrainLoader(ds, batch_size=4, seed=77, shuffle=True, drop_last=True)
    ref_loader.set_epoch(2)
    full_batches = list(ref_loader)
    assert len(full_batches) == 5

    partial = PretrainLoader(ds, batch_size=4, seed=77, shuffle=True, drop_last=True)
    partial.set_epoch(2)
    it = iter(partial)
    consumed = [next(it), next(it)]
    state = partial.state_dict()

    assert set(state.keys()) == {"epoch", "offset", "seed"}
    assert state["epoch"] == 2
    assert state["seed"] == 77
    assert state["offset"] > 0

    resumed = PretrainLoader(ds, batch_size=4, seed=77, shuffle=True, drop_last=True)
    resumed.load_state_dict(state)
    remaining = list(resumed)

    assert len(consumed) + len(remaining) == len(full_batches)
    for got, exp in zip(remaining, full_batches[2:], strict=True):
        for key in ("input_ids", "labels", "loss_mask", "domain_id", "num_bytes"):
            assert torch.equal(got[key], exp[key])


def test_distributed_rank_and_world_size_disjoint_partitioning() -> None:
    """Spec §5 (PretrainLoader): ranks receive equal-length disjoint shards of the epoch."""
    ds = _SyntheticWindowDataset(num_windows=16, seq_len=4)
    r0 = PretrainLoader(ds, batch_size=2, seed=99, shuffle=True, rank=0, world_size=2)
    r1 = PretrainLoader(ds, batch_size=2, seed=99, shuffle=True, rank=1, world_size=2)

    assert len(r0) == 4
    assert len(r1) == 4

    ids_r0 = {int(v) // 100 for b in r0 for v in b["input_ids"][:, 0].tolist()}
    ids_r1 = {int(v) // 100 for b in r1 for v in b["input_ids"][:, 0].tolist()}
    assert ids_r0.isdisjoint(ids_r1)
    assert ids_r0 | ids_r1 == set(range(16))


def test_drop_last_false_and_invalid_arguments() -> None:
    """Spec §5 (PretrainLoader): drop_last=False keeps tail batch; bad args raise ValueError."""
    ds = _SyntheticWindowDataset(num_windows=7, seq_len=4)
    keep_tail = PretrainLoader(ds, batch_size=3, shuffle=False, drop_last=False)
    batches = list(keep_tail)
    assert [b["input_ids"].shape[0] for b in batches] == [3, 3, 1]

    for bad_kwargs in (
        {"batch_size": 0},
        {"batch_size": -2},
        {"batch_size": 2, "world_size": 0},
        {"batch_size": 2, "rank": -1, "world_size": 2},
        {"batch_size": 2, "rank": 2, "world_size": 2},
    ):
        with pytest.raises(ValueError):
            PretrainLoader(ds, **bad_kwargs)  # type: ignore[arg-type]
