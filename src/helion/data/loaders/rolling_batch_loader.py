"""Trainer-compatible batch loader wrapping ``RollingTokenDataset``."""

from __future__ import annotations

import math
import queue
import threading
import time
from collections.abc import Iterator, Sequence
from typing import Any

import torch
from loguru import logger
from torch import Tensor

from helion.core.registry import LOADERS
from helion.data.datasets.rolling_token_dataset import RollingTokenDataset

_EOF = object()


@LOADERS.register("rolling_batch_loader")
class RollingBatchLoader:
    """Yields ``{"input_ids", "labels"}`` batches from rolling shards and evicts on checkpoint."""

    last_wait_seconds: float
    total_wait_seconds: float

    def __init__(
        self, dataset: RollingTokenDataset, prefetch_batches: int = 8,
        pin_memory: bool = False, token_byte_lengths: Sequence[int] | Tensor | None = None,
    ) -> None:
        """Bind a ``RollingTokenDataset`` configured with ``seq_len = target_seq_len + 1``."""
        if dataset.seq_len < 2:
            raise ValueError(f"RollingTokenDataset seq_len must be >= 2, got {dataset.seq_len}.")
        if prefetch_batches < 0:
            raise ValueError(f"prefetch_batches must be >= 0, got {prefetch_batches}.")
        self.dataset = dataset
        self.prefetch_batches, self.pin_memory = int(prefetch_batches), bool(pin_memory)
        self._byte_lut: Tensor | None = (
            torch.as_tensor(token_byte_lengths, dtype=torch.long).detach().cpu()
            if token_byte_lengths is not None else None
        )
        self._epoch, self._step = 0, 0
        self.last_wait_seconds, self.total_wait_seconds = 0.0, 0.0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def state_dict(self) -> dict[str, Any]:
        """Return resumable cursor state plus embedded producer state when available."""
        tokens_per_step = self.dataset.batch_size * self.dataset.seq_len
        state: dict[str, Any] = {
            "epoch": self._epoch, "step": self._step,
            "batch_size": self.dataset.batch_size, "token_cursor": self._step * tokens_per_step,
        }
        if (producer_state := self.dataset.export_producer_state(step=self._step)):
            state["producer_state"] = producer_state
        return state

    def _resolve_resumed_step(self, state: dict[str, Any]) -> int:
        """Map saved cursor into current ``batch_size`` steps, avoiding evicted shards."""
        raw_step = int(state["step"])
        tokens_per_step = self.dataset.batch_size * self.dataset.seq_len
        saved_cursor, saved_bs = state.get("token_cursor"), state.get("batch_size")
        token_cursor = (
            0 if raw_step <= 0
            else int(saved_cursor) if saved_cursor is not None
            else raw_step * int(saved_bs) * self.dataset.seq_len if saved_bs is not None
            else raw_step * tokens_per_step
        )
        step = token_cursor // tokens_per_step
        if step != raw_step:
            logger.info(
                "Rescaled rolling loader step {} -> {} for batch_size={} (token_cursor={}).",
                raw_step, step, self.dataset.batch_size, token_cursor,
            )
        if not self.dataset.has_manifest():
            return step
        start_token = step * tokens_per_step
        entries = self.dataset.manifest.load_entries()
        evicted = any(
            e.get("status") == "evicted" and int(e["first_token"]) <= start_token < int(e["last_token"])  # noqa: E501
            for e in entries
        )
        if evicted and (ready := [e for e in entries if e.get("status") == "ready"]):
            new_step = math.ceil(int(ready[0]["first_token"]) / tokens_per_step)
            logger.warning(
                "Resumed token position {} fell in evicted shard; advancing step {} -> {}.",
                start_token, step, new_step,
            )
            return new_step
        return step

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore cursor state, rebasing local step to 0 if resuming into a wiped cache."""
        self._epoch = int(state["epoch"])
        if not self.dataset.has_manifest() and isinstance((ps := state.get("producer_state")), dict):  # noqa: E501
            self.dataset.restore_producer_state(ps)
            self._step = 0
            return
        self._step = self._resolve_resumed_step(state)

    def set_epoch(self, epoch: int) -> None:
        """Update epoch index (rolling streams are single-pass, so step stays intact)."""
        if epoch < 0:
            raise ValueError(f"epoch must be >= 0, got {epoch}.")
        self._epoch = epoch

    def on_checkpoint(self, next_step: int) -> int:
        """Evict shards strictly behind ``next_step`` after a checkpoint has been saved."""
        return self.dataset.on_checkpoint(next_step)

    def close(self) -> None:
        """Signal the background prefetch thread (if active) to stop and join it."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def _prepare_batch(self, tokens: Tensor) -> dict[str, Tensor]:
        """Slice shifted ``input_ids``/``labels``, optional exact ``num_bytes``, and pin."""
        input_ids = tokens[:, :-1].contiguous()  # (B, T)
        labels = tokens[:, 1:].contiguous()  # (B, T)
        batch: dict[str, Tensor] = {
            "input_ids": input_ids.pin_memory() if self.pin_memory else input_ids,
            "labels": labels.pin_memory() if self.pin_memory else labels,
        }
        if self._byte_lut is not None and self._byte_lut.numel() > 0:
            safe_ids = labels.clamp(min=0, max=self._byte_lut.numel() - 1)  # (B, T)
            num_bytes = self._byte_lut[safe_ids].masked_fill(labels < 0, 0).sum(dim=-1)  # (B,)
            batch["num_bytes"] = num_bytes.pin_memory() if self.pin_memory else num_bytes
        return batch

    def _iter_sync(self) -> Iterator[dict[str, Tensor]]:
        """Synchronously read batches on the caller thread until EOF."""
        while True:
            prev_stall = self.dataset.stall_s
            try:
                tokens = self.dataset.batch(self._step)  # (B, T + 1)
            except EOFError:
                return
            wait = self.dataset.stall_s - prev_stall
            self.last_wait_seconds = wait
            self.total_wait_seconds += wait
            self._step += 1
            yield self._prepare_batch(tokens)

    def _put_item(self, out_q: queue.Queue[Any], item: Any) -> bool:
        """Enqueue ``item`` unless ``self._stop_event`` is set first."""
        while not self._stop_event.is_set():
            try:
                out_q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _prefetch_loop(self, start_step: int, out_q: queue.Queue[Any]) -> None:
        """Background daemon reading shards ahead into a bounded queue."""
        next_step = start_step
        try:
            while not self._stop_event.is_set():
                try:
                    tokens = self.dataset.batch(next_step)  # (B, T + 1)
                except EOFError:
                    self._put_item(out_q, _EOF)
                    return
                if not self._put_item(out_q, self._prepare_batch(tokens)):
                    return
                next_step += 1
        except BaseException as exc:  # pragma: no cover - propagated to consumer
            self._put_item(out_q, exc)

    def __iter__(self) -> Iterator[dict[str, Tensor]]:
        """Stream shifted ``input_ids``/``labels`` batches until the producer marks EOF."""
        if self.prefetch_batches == 0:
            yield from self._iter_sync()
            return
        self.close()
        self._stop_event = threading.Event()
        out_q: queue.Queue[Any] = queue.Queue(maxsize=self.prefetch_batches)
        t_args = (self._step, out_q)
        self._thread = threading.Thread(target=self._prefetch_loop, args=t_args, daemon=True)
        self._thread.start()
        try:
            while True:
                t0 = time.perf_counter()
                item = out_q.get()
                wait = time.perf_counter() - t0
                self.last_wait_seconds = wait
                self.total_wait_seconds += wait
                if item is _EOF:
                    return
                if isinstance(item, BaseException):
                    raise item
                self._step += 1
                yield item
        finally:
            self.close()
