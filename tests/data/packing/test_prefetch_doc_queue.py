"""Unit tests for PrefetchDocQueue."""

from __future__ import annotations

import itertools
import threading
import time
from collections.abc import Iterator

import pytest

from helion.data.packing.prefetch_doc_queue import PrefetchDocQueue


def test_pop_batch_drains_all_docs_until_eof() -> None:
    """pop_batch drains documents in bounded batches and returns [] after EOF."""
    docs = [f"doc_{i}" for i in range(10)]
    pq = PrefetchDocQueue(docs, buffer_docs=4)
    try:
        collected: list[str] = []
        while True:
            batch = pq.pop_batch(max_docs=3)
            if not batch:
                break
            assert 1 <= len(batch) <= 3
            collected.extend(batch)
        assert collected == docs
        assert pq.pop_batch(max_docs=3) == []
    finally:
        pq.close()


def test_external_stop_event_cancels_promptly() -> None:
    """Setting external stop_event makes pop_batch return [] without hanging."""
    gate = threading.Event()
    stop_event = threading.Event()

    def _blocking_docs() -> Iterator[str]:
        gate.wait(timeout=5.0)
        yield "never_reached"

    pq = PrefetchDocQueue(_blocking_docs(), buffer_docs=2, stop_event=stop_event)
    try:
        timer = threading.Timer(0.05, stop_event.set)
        timer.start()
        try:
            start = time.monotonic()
            result = pq.pop_batch(max_docs=4)
            elapsed = time.monotonic() - start
        finally:
            timer.cancel()
            gate.set()
        assert result == []
        assert elapsed < 2.0
    finally:
        pq.close()


def test_producer_exception_reraised_after_buffered_docs() -> None:
    """Buffered documents are returned before re-raising a producer exception."""
    ready = threading.Event()

    def _failing_docs() -> Iterator[str]:
        yield "doc_0"
        yield "doc_1"
        ready.set()
        raise RuntimeError("producer boom")

    pq = PrefetchDocQueue(_failing_docs(), buffer_docs=8)
    try:
        assert ready.wait(timeout=2.0)
        # Wait briefly so the exception is enqueued behind the buffered docs.
        deadline = time.monotonic() + 2.0
        while pq._thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.005)

        received: list[str] = []
        with pytest.raises(RuntimeError, match="producer boom"):
            while True:
                batch = pq.pop_batch(max_docs=8)
                if not batch:
                    break
                received.extend(batch)
        assert received == ["doc_0", "doc_1"]
        assert pq.pop_batch(max_docs=8) == []
    finally:
        pq.close()


def test_close_unblocks_full_queue_producer_and_joins() -> None:
    """close() drains a full queue so a blocked producer thread exits cleanly."""
    infinite_docs = (f"doc_{i}" for i in itertools.count())
    pq = PrefetchDocQueue(infinite_docs, buffer_docs=2)
    # Wait until the bounded queue is full and producer is blocked in _put.
    deadline = time.monotonic() + 2.0
    while pq._queue.qsize() < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert pq._queue.qsize() == 2

    pq.close()
    assert not pq._thread.is_alive()
    assert pq.pop_batch(max_docs=4) == []


def test_invalid_arguments_raise_value_error() -> None:
    """buffer_docs < 1 and max_docs < 1 raise ValueError."""
    with pytest.raises(ValueError, match="buffer_docs"):
        PrefetchDocQueue([], buffer_docs=0)

    pq = PrefetchDocQueue([], buffer_docs=2)
    try:
        with pytest.raises(ValueError, match="max_docs"):
            pq.pop_batch(max_docs=0)
    finally:
        pq.close()
