"""Bounded rolling producer that packs streaming documents into token shards."""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from threading import Event

import numpy as np
from loguru import logger

from helion.data.packing.rolling_manifest import RollingManifest

_VALID_DTYPES = frozenset({"uint16", "int32"})
_BYTES_PER_GB = 1024**3


class RollingProducer:
    """Packs encoded documents into bounded ``shard_NNNNNN.bin`` files."""

    def __init__(
        self,
        cache_dir: str | Path,
        budget_gb: float = 50.0,
        shard_tokens: int = 1_000_000,
        poll_seconds: float = 0.05,
        dtype: str = "uint16",
        seed: int = 42,
    ) -> None:
        """Validate producer settings and initialize manifest handle."""
        if budget_gb <= 0:
            raise ValueError(f"budget_gb must be > 0, got {budget_gb}")
        if shard_tokens < 2:
            raise ValueError(f"shard_tokens must be >= 2, got {shard_tokens}")
        if dtype not in _VALID_DTYPES:
            raise ValueError(f"dtype must be one of {sorted(_VALID_DTYPES)}, got {dtype!r}")
        if poll_seconds <= 0:
            raise ValueError(f"poll_seconds must be > 0, got {poll_seconds}")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.budget_gb = float(budget_gb)
        self.budget_bytes = int(self.budget_gb * _BYTES_PER_GB)
        self.shard_tokens = int(shard_tokens)
        self.poll_seconds = float(poll_seconds)
        self.dtype = dtype
        self.seed = int(seed)
        self._np_dtype = np.dtype(dtype)
        self._bytes_per_token = int(self._np_dtype.itemsize)
        self._max_token_id = int(np.iinfo(self._np_dtype).max)
        if self.shard_tokens * self._bytes_per_token > self.budget_bytes:
            raise ValueError(
                f"Single shard ({self.shard_tokens * self._bytes_per_token}B) exceeds "
                f"budget_bytes ({self.budget_bytes}B)."
            )
        self.manifest = RollingManifest(self.cache_dir)
        self.done_path = self.cache_dir / "producer.done"

    def _wait_for_budget(self, shard_bytes: int, stop_event: Event | None) -> bool:
        """Block until adding ``shard_bytes`` fits within ``budget_bytes``."""
        if shard_bytes > self.budget_bytes:
            raise ValueError(
                f"Shard size ({shard_bytes}B) exceeds budget_bytes ({self.budget_bytes}B)."
            )
        while self.manifest.total_ready_bytes() + shard_bytes > self.budget_bytes:
            if stop_event is not None and stop_event.is_set():
                return False
            logger.debug(
                "RollingProducer waiting for budget: ready={}B + shard={}B > budget={}B",
                self.manifest.total_ready_bytes(),
                shard_bytes,
                self.budget_bytes,
            )
            time.sleep(self.poll_seconds)
        return True

    def _flush_shard(
        self,
        shard_id: int,
        tokens: list[int],
        first_token: int,
        stop_event: Event | None,
    ) -> bool:
        """Atomically write one token shard and append its manifest entry."""
        arr = np.asarray(tokens, dtype=self._np_dtype)
        shard_bytes = int(arr.nbytes)
        if not self._wait_for_budget(shard_bytes, stop_event):
            return False
        filename = f"shard_{shard_id:06d}.bin"
        final_path = self.cache_dir / filename
        tmp_path = self.cache_dir / f"{filename}.tmp"
        with tmp_path.open("wb") as fh:
            arr.tofile(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, final_path)
        sha256 = self.manifest.compute_sha256(final_path)
        self.manifest.append(
            {
                "shard_id": shard_id,
                "file": filename,
                "num_tokens": len(tokens),
                "size_bytes": shard_bytes,
                "sha256": sha256,
                "first_token": first_token,
                "last_token": first_token + len(tokens),
                "seed": self.seed,
                "status": "ready",
            }
        )
        return True

    def _check_token(self, raw_tok: int, label: str = "Token") -> int:
        """Validate a single token ID fits in ``self.dtype``."""
        tok = int(raw_tok)
        if tok < 0 or tok > self._max_token_id:
            raise ValueError(
                f"{label} ID {tok} out of range [0, {self._max_token_id}] for "
                f"dtype={self.dtype!r}; use dtype='int32'."
            )
        return tok

    def _encode_documents(
        self,
        documents: Iterable[str],
        encode_fn: Callable[[str], Sequence[int]],
        eos_id: int | None,
        stop_event: Event | None,
    ) -> Iterable[int]:
        """Yield bounds-checked token IDs from documents, appending optional EOS."""
        for doc in documents:
            if stop_event is not None and stop_event.is_set():
                return
            for raw_tok in encode_fn(doc):
                yield self._check_token(raw_tok)
            if eos_id is not None:
                yield self._check_token(eos_id, "EOS token")

    def _stream_source(
        self,
        source_fn: Callable[[Path], Iterable[str]],
        temp_dir: Path,
        encode_fn: Callable[[str], Sequence[int]],
        eos_id: int | None,
        buffer: list[int],
        state: list[int],
        stop_event: Event | None,
    ) -> bool:
        """Consume one source callback, flushing full shards; return False if stopped."""
        token_iter = self._encode_documents(source_fn(temp_dir), encode_fn, eos_id, stop_event)
        for token in token_iter:
            buffer.append(token)
            if len(buffer) >= self.shard_tokens:
                chunk = buffer[: self.shard_tokens]
                del buffer[: self.shard_tokens]
                if not self._flush_shard(state[0], chunk, state[1], stop_event):
                    return False
                state[0] += 1
                state[1] += len(chunk)
                state[2] += 1
        return stop_event is None or not stop_event.is_set()

    def produce(
        self,
        sources: Sequence[Callable[[Path], Iterable[str]]],
        encode_fn: Callable[[str], Sequence[int]],
        eos_id: int | None = None,
        stop_event: Event | None = None,
    ) -> int:
        """Stream all sources into rolling shards and return shards written."""
        self.done_path.unlink(missing_ok=True)
        temp_dir = self.cache_dir / "_tmp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        existing = self.manifest.load_entries()
        shard_id = max((int(e["shard_id"]) for e in existing), default=-1) + 1
        next_token = max((int(e["last_token"]) for e in existing), default=0)
        state = [shard_id, next_token, 0]  # [shard_id, next_token, written]
        buffer: list[int] = []
        stopped = False
        try:
            for source_fn in sources:
                if stop_event is not None and stop_event.is_set():
                    stopped = True
                    break
                if not self._stream_source(
                    source_fn, temp_dir, encode_fn, eos_id, buffer, state, stop_event
                ):
                    stopped = True
                    break
            if not stopped and buffer and self._flush_shard(state[0], buffer, state[1], stop_event):
                state[2] += 1
            if not stopped:
                self.done_path.write_text(f"written={state[2]}\n", encoding="utf-8")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)
        logger.info("RollingProducer finished: written={} stopped={}", state[2], stopped)
        return state[2]
