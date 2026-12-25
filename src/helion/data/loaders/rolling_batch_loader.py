"""Trainer-compatible batch loader wrapping ``RollingTokenDataset``."""

from __future__ import annotations

from collections.abc import Iterator

from torch import Tensor

from helion.core.registry import LOADERS
from helion.data.datasets.rolling_token_dataset import RollingTokenDataset


@LOADERS.register("rolling_batch_loader")
class RollingBatchLoader:
    """Yields ``{"input_ids", "labels"}`` batches from rolling shards and evicts on checkpoint."""

    last_wait_seconds: float
    total_wait_seconds: float

    def __init__(self, dataset: RollingTokenDataset) -> None:
        """Bind a ``RollingTokenDataset`` configured with ``seq_len = target_seq_len + 1``."""
        if dataset.seq_len < 2:
            raise ValueError(
                f"RollingTokenDataset seq_len must be >= 2 for shifted targets, "
                f"got {dataset.seq_len}."
            )
        self.dataset = dataset
        self._epoch = 0
        self._step = 0
        self.last_wait_seconds = 0.0
        self.total_wait_seconds = 0.0

    def state_dict(self) -> dict[str, int]:
        """Return resumable cursor state ``{"epoch", "step"}``."""
        return {"epoch": self._epoch, "step": self._step}

    def load_state_dict(self, state: dict[str, int]) -> None:
        """Restore resumable cursor state."""
        self._epoch = int(state["epoch"])
        self._step = int(state["step"])

    def set_epoch(self, epoch: int) -> None:
        """Update epoch index (rolling streams are single-pass, so step stays intact)."""
        if epoch < 0:
            raise ValueError(f"epoch must be >= 0, got {epoch}.")
        self._epoch = epoch

    def on_checkpoint(self, next_step: int) -> int:
        """Evict shards strictly behind ``next_step`` after a checkpoint has been saved."""
        return self.dataset.on_checkpoint(next_step)

    def __iter__(self) -> Iterator[dict[str, Tensor]]:
        """Stream shifted ``input_ids``/``labels`` batches until the producer marks EOF."""
        while True:
            prev_stall = self.dataset.stall_s
            try:
                tokens = self.dataset.batch(self._step)  # (B, T + 1)
            except EOFError:
                return
            wait = self.dataset.stall_s - prev_stall
            self.last_wait_seconds = wait
            self.total_wait_seconds += wait
            input_ids = tokens[:, :-1].contiguous()  # (B, T)
            labels = tokens[:, 1:].contiguous()  # (B, T)
            self._step += 1
            yield {"input_ids": input_ids, "labels": labels}
