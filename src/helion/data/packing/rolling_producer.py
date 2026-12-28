"""Bounded rolling producer that packs streaming documents into token shards."""

from __future__ import annotations

import itertools
import json
import os
import shutil
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from threading import Event
from typing import Any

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
        max_tokens = getattr(source_fn, "max_tokens", None)
        emitted = 0
        token_iter = self._encode_documents(source_fn(temp_dir), encode_fn, eos_id, stop_event)
        for token in token_iter:
            buffer.append(token)
            emitted += 1
            if len(buffer) >= self.shard_tokens:
                chunk = buffer[: self.shard_tokens]
                del buffer[: self.shard_tokens]
                if not self._flush_shard(state[0], chunk, state[1], stop_event):
                    return False
                state[0] += 1
                state[1] += len(chunk)
                state[2] += 1
            if max_tokens is not None and emitted >= max_tokens:
                break
        return stop_event is None or not stop_event.is_set()

    def _load_interleave_state(self, filename: str = "interleave_state.json") -> dict[str, Any]:
        """Load persisted interleave counters and doc offsets if present."""
        path = self.cache_dir / filename
        if not path.is_file():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Ignoring unreadable {}: {}", filename, exc)
            return {}

    def _save_interleave_state(
        self,
        emitted_total: int,
        emitted_by_source: dict[str, int],
        repeats_by_source: dict[str, int],
        docs_consumed_by_source: dict[str, int],
        filename: str = "interleave_state.json",
    ) -> None:
        """Atomically persist cumulative token counters and doc offsets for exact resume."""
        path = self.cache_dir / filename
        tmp = path.with_suffix(".json.tmp")
        payload = {
            "emitted_total": emitted_total,
            "emitted_by_source": emitted_by_source,
            "repeats_by_source": repeats_by_source,
            "docs_consumed_by_source": docs_consumed_by_source,
            "seed": self.seed,
        }
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def _log_ratios(
        self, emitted_total: int, emitted_by_source: dict[str, int]
    ) -> None:
        if emitted_total <= 0:
            return
        summary = ", ".join(
            f"{k}={100.0 * v / emitted_total:.2f}%"
            for k, v in emitted_by_source.items()
        )
        logger.info("Interleave realized ratios @ {} tokens: {}", emitted_total, summary)

    def _produce_sequence_interleaved(
        self,
        sources: Sequence[Callable[[Path], Iterable[str]]],
        temp_dir: Path,
        encode_fn: Callable[[str], Sequence[int]],
        eos_id: int | None,
        buffer: list[int],
        state: list[int],
        stop_event: Event | None,
    ) -> bool:
        """Schedule pure ``unit_tokens`` sequences by cumulative token deficit."""
        unit = int(getattr(sources[0], "interleave_unit_tokens", self.shard_tokens))
        total_cap_raw = getattr(sources[0], "total_tokens", None)
        total_cap = int(total_cap_raw) if total_cap_raw is not None else None
        on_exhaust = str(getattr(sources[0], "on_exhaust", "error"))
        max_repeats = int(getattr(sources[0], "max_repeats", 0))
        report_every = int(getattr(sources[0], "report_every_tokens", 100_000_000))
        state_file = str(getattr(sources[0], "state_filename", "interleave_state.json"))
        names = [str(getattr(src, "source_name", f"src_{i}")) for i, src in enumerate(sources)]
        weights = [float(getattr(src, "interleave_weight", 1.0)) for src in sources]
        w_sum = sum(weights)
        norm_w = [w / w_sum for w in weights]
        prev = self._load_interleave_state(state_file)
        if prev:
            logger.info(
                "Resuming {} from emitted_total={} tokens ({} source offsets).",
                state_file,
                prev.get("emitted_total", 0),
                len(prev.get("docs_consumed_by_source") or {}),
            )
        else:
            logger.info(
                "Initial sequence {} ({} sources, unit_tokens={}): {}",
                state_file,
                len(names),
                unit,
                ", ".join(f"{n}={w:.3f}" for n, w in zip(names, norm_w, strict=True)),
            )
        prev_emitted = prev.get("emitted_by_source") or {}
        prev_repeats = prev.get("repeats_by_source") or {}
        prev_docs = prev.get("docs_consumed_by_source") or {}
        emitted_by_source: dict[str, int] = {n: int(prev_emitted.get(n, 0)) for n in names}
        repeats_by_source: dict[str, int] = {n: int(prev_repeats.get(n, 0)) for n in names}
        docs_consumed: dict[str, int] = {n: int(prev_docs.get(n, 0)) for n in names}
        emitted = int(prev.get("emitted_total", 0))
        # Snapshot last committed (flushed) counters so stopping mid-buffer never loses tokens/docs.
        saved_emitted = emitted
        saved_by_source = dict(emitted_by_source)
        saved_repeats = dict(repeats_by_source)
        saved_docs = dict(docs_consumed)
        next_report = ((emitted // report_every) + 1) * report_every

        def _make_iter(i: int, skip_docs: int) -> Any:
            src_docs = itertools.islice(sources[i](temp_dir), skip_docs, None)

            def _counted() -> Iterable[str]:
                for doc in src_docs:
                    docs_consumed[names[i]] += 1
                    yield doc

            return iter(self._encode_documents(_counted(), encode_fn, eos_id, stop_event))

        iters = [_make_iter(i, docs_consumed[names[i]]) for i in range(len(sources))]
        active = list(range(len(sources)))
        while active and (total_cap is None or emitted < total_cap):
            if stop_event is not None and stop_event.is_set():
                return False
            # Pick the active source furthest behind its target cumulative token share.
            idx = max(
                active,
                key=lambda i: (emitted * norm_w[i]) - emitted_by_source[names[i]],
            )
            name = names[idx]
            seq_budget = unit if total_cap is None else min(unit, total_cap - emitted)
            taken = 0
            while taken < seq_budget:
                try:
                    buffer.append(next(iters[idx]))
                    taken += 1
                    emitted += 1
                    emitted_by_source[name] += 1
                    if len(buffer) >= self.shard_tokens:
                        chunk = buffer[: self.shard_tokens]
                        del buffer[: self.shard_tokens]
                        if not self._flush_shard(state[0], chunk, state[1], stop_event):
                            # Roll back to last flushed shard state (never count unflushed chunk).
                            self._save_interleave_state(saved_emitted, saved_by_source, saved_repeats, saved_docs, state_file)  # noqa: E501
                            return False
                        state[0] += 1
                        state[1] += len(chunk)
                        state[2] += 1
                        saved_emitted = emitted
                        saved_by_source = dict(emitted_by_source)
                        saved_repeats = dict(repeats_by_source)
                        saved_docs = dict(docs_consumed)
                        self._save_interleave_state(saved_emitted, saved_by_source, saved_repeats, saved_docs, state_file)  # noqa: E501
                except StopIteration:
                    if on_exhaust == "repeat" and repeats_by_source[name] < max_repeats:
                        repeats_by_source[name] += 1
                        docs_consumed[name] = 0
                        logger.warning(
                            "Source '{}' exhausted; starting repeat {}/{}.",
                            name, repeats_by_source[name], max_repeats,
                        )
                        iters[idx] = _make_iter(idx, 0)
                        continue
                    if on_exhaust == "error" and (total_cap is None or emitted < total_cap):
                        self._save_interleave_state(emitted, emitted_by_source, repeats_by_source, docs_consumed, state_file)  # noqa: E501
                        raise RuntimeError(
                            f"Source '{name}' exhausted at {emitted_by_source[name]} tokens "
                            f"(total emitted={emitted}/{total_cap}); refusing to drop stream."
                        ) from None
                    active.remove(idx)
                    break
            if emitted >= next_report:
                self._log_ratios(emitted, emitted_by_source)
                next_report += report_every
        if stop_event is not None and stop_event.is_set():
            self._save_interleave_state(saved_emitted, saved_by_source, saved_repeats, saved_docs, state_file)  # noqa: E501
            return False
        self._save_interleave_state(emitted, emitted_by_source, repeats_by_source, docs_consumed, state_file)  # noqa: E501
        self._log_ratios(emitted, emitted_by_source)
        return True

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
            if sources and getattr(sources[0], "interleave_weight", None) is not None:
                stopped = not self._produce_sequence_interleaved(
                    sources, temp_dir, encode_fn, eos_id, buffer, state, stop_event
                )
            else:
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
