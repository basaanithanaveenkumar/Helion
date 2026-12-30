"""Deterministic, resumable, distributed-capable pretraining DataLoader."""

import time
from collections.abc import Iterator

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset

from helion.core.registry import LOADERS


@LOADERS.register("pretrain")
class PretrainLoader:
    """Seeded resumable DataLoader tracking data-loader wait time."""

    last_wait_seconds: float
    total_wait_seconds: float

    def __init__(
        self,
        dataset: Dataset[dict[str, Tensor]],
        batch_size: int,
        seed: int = 42,
        shuffle: bool = True,
        drop_last: bool = True,
        num_workers: int = 0,
        pin_memory: bool = False,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        """Validate batch size, rank/world_size, and initialize sampler state."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        if world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {world_size}.")
        if not 0 <= rank < world_size:
            raise ValueError(f"rank ({rank}) must be in [0, {world_size}).")
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.rank = rank
        self.world_size = world_size
        self._epoch = 0
        self._offset = 0
        self.last_wait_seconds = 0.0
        self.total_wait_seconds = 0.0

    def _rank_indices(self) -> list[int]:
        """Return deterministic index ordering assigned to this distributed rank."""
        total = len(self.dataset)  # type: ignore[arg-type]
        if self.shuffle:
            gen = torch.Generator()
            gen.manual_seed(self.seed + self._epoch)
            indices = torch.randperm(total, generator=gen).tolist()
        else:
            indices = list(range(total))
        return indices[self.rank :: self.world_size]

    def state_dict(self) -> dict[str, int]:
        """Return resumable cursor state ``{"epoch", "offset", "seed"}``."""
        return {"epoch": self._epoch, "offset": self._offset, "seed": self.seed}

    def load_state_dict(self, state: dict[str, int]) -> None:
        """Restore resumable cursor state."""
        self._epoch = int(state["epoch"])
        self._offset = int(state["offset"])
        self.seed = int(state["seed"])

    def set_epoch(self, epoch: int) -> None:
        """Set epoch for deterministic shuffling and reset sample offset."""
        if epoch < 0:
            raise ValueError(f"epoch must be >= 0, got {epoch}.")
        self._epoch = epoch
        self._offset = 0

    def __len__(self) -> int:
        """Return number of batches per epoch for this rank."""
        n_samples = len(self._rank_indices())
        if self.drop_last:
            return n_samples // self.batch_size
        return (n_samples + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[dict[str, Tensor]]:
        """Yield collated batches while recording data-loader wait time."""
        indices = self._rank_indices()[self._offset :]
        if not indices:
            return
        subset: Subset[dict[str, Tensor]] = Subset(self.dataset, indices)
        loader = DataLoader(
            subset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=self.drop_last,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            prefetch_factor=4 if self.num_workers > 0 else None,
        )
        iterator = iter(loader)
        while True:
            t0 = time.perf_counter()
            try:
                batch = next(iterator)
            except StopIteration:
                break
            wait = time.perf_counter() - t0
            self.last_wait_seconds = wait
            self.total_wait_seconds += wait
            self._offset += int(batch["input_ids"].shape[0])
            yield batch
