"""Bounded background document prefetch queue for parallel streaming sources."""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterable
from typing import Any

_EOF = object()


class PrefetchDocQueue:
    """Prefetches string documents from an iterable on a daemon thread in batches."""

    def __init__(
        self,
        docs: Iterable[str],
        buffer_docs: int = 128,
        stop_event: Any | None = None,
    ) -> None:
        """Start a daemon thread pulling from ``docs`` into a bounded queue (single-consumer)."""
        if buffer_docs < 1:
            raise ValueError(f"buffer_docs must be >= 1, got {buffer_docs}.")
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=buffer_docs)
        self._external_stop = stop_event
        self._stop = threading.Event()
        self._eof = False
        self._deferred: Any | None = None
        self._thread = threading.Thread(target=self._run, args=(docs,), daemon=True)
        self._thread.start()

    def _is_stopped(self) -> bool:
        """Return True when local close or external stop event is active."""
        return self._stop.is_set() or (
            self._external_stop is not None and bool(self._external_stop.is_set())
        )

    def _put(self, item: Any) -> bool:
        """Enqueue ``item`` unless stopped first."""
        while not self._is_stopped():
            try:
                self._queue.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _run(self, docs: Iterable[str]) -> None:
        """Background producer pushing documents, then ``_EOF`` or a caught exception."""
        try:
            for doc in docs:
                if self._is_stopped():
                    return
                if not self._put(doc):
                    return
        except BaseException as exc:  # pragma: no cover - re-raised on consumer thread
            self._put(exc)
            return
        self._put(_EOF)

    def _consume_deferred(self) -> list[str]:
        """Handle a buffered ``_EOF`` or exception captured during an earlier drain."""
        item = self._deferred
        self._deferred = None
        if item is _EOF:
            self._eof = True
            return []
        if isinstance(item, BaseException):
            self._eof = True
            raise item
        return []

    def pop_batch(self, max_docs: int = 32) -> list[str]:
        """Block for the next document, then drain up to ``max_docs - 1`` ready items."""
        if max_docs < 1:
            raise ValueError(f"max_docs must be >= 1, got {max_docs}.")
        if self._eof:
            return []
        if self._deferred is not None:
            return self._consume_deferred()
        while True:
            if self._is_stopped():
                self._eof = True
                return []
            try:
                first = self._queue.get(timeout=0.05)
                break
            except queue.Empty:
                continue
        if first is _EOF:
            self._eof = True
            return []
        if isinstance(first, BaseException):
            self._eof = True
            raise first
        batch: list[str] = [first]
        while len(batch) < max_docs:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is _EOF or isinstance(item, BaseException):
                self._deferred = item
                break
            batch.append(item)
        return batch

    def request_stop(self) -> None:
        """Signal the background thread to exit and drain the queue to unblock ``put``."""
        self._stop.set()
        self._eof = True
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def join(self, timeout: float = 2.0) -> None:
        """Join the background thread up to ``timeout`` seconds."""
        if self._thread.is_alive():
            self._thread.join(timeout=max(0.0, timeout))

    def close(self) -> None:
        """Stop the background thread, unblock any full queue put, and join briefly."""
        self.request_stop()
        self.join(timeout=2.0)
