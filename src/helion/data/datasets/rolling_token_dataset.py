"""Memmap-backed rolling token-shard reader with checkpoint-gated eviction."""

from __future__ import annotations

import bisect
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from helion.core.registry import DATASETS
from helion.data.packing.rolling_manifest import RollingManifest

_VALID_DTYPES = frozenset({"uint16", "int32"})


@DATASETS.register("rolling_token")
class RollingTokenDataset:
    """Reads contiguous token batches across ready rolling ``.bin`` shards."""

    def __init__(
        self,
        cache_dir: str | Path,
        seq_len: int,
        batch_size: int = 1,
        budget_gb: float | None = None,
        min_lookahead_shards: int = 1,
        poll_seconds: float = 0.05,
        dtype: str = "uint16",
    ) -> None:
        """Validate reader parameters and initialize manifest handle."""
        if seq_len < 2:
            raise ValueError(f"seq_len must be >= 2, got {seq_len}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if budget_gb is not None and budget_gb <= 0:
            raise ValueError(f"budget_gb must be > 0 when set, got {budget_gb}")
        if min_lookahead_shards < 1:
            raise ValueError(f"min_lookahead_shards must be >= 1, got {min_lookahead_shards}")
        if dtype not in _VALID_DTYPES:
            raise ValueError(f"dtype must be one of {sorted(_VALID_DTYPES)}, got {dtype!r}")
        if poll_seconds <= 0:
            raise ValueError(f"poll_seconds must be > 0, got {poll_seconds}")
        self.cache_dir = Path(cache_dir)
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.budget_gb = float(budget_gb) if budget_gb is not None else None
        self.min_lookahead_shards = int(min_lookahead_shards)
        self.poll_seconds = float(poll_seconds)
        self.dtype = dtype
        self._np_dtype = np.dtype(dtype)
        self.manifest = RollingManifest(self.cache_dir)
        self.done_path = self.cache_dir / "producer.done"
        self.stall_s: float = 0.0
        self._lock = threading.Lock()
        self._memmaps: dict[int, np.memmap[Any, Any]] = {}
        self._ready_entries: list[dict[str, Any]] = []
        self._ready_ends: list[int] = []

    @staticmethod
    def validate_budget_for_checkpoint(
        budget_bytes: int,
        tokens_per_checkpoint: int,
        shard_bytes: int,
        min_lookahead_shards: int = 2,
        bytes_per_token: int = 2,
    ) -> None:
        """Guard against deadlock by ensuring budget exceeds checkpoint window plus lookahead."""
        required = tokens_per_checkpoint * bytes_per_token + min_lookahead_shards * shard_bytes
        if budget_bytes <= required:
            raise ValueError(
                f"budget_bytes ({budget_bytes}) must exceed required checkpoint+lookahead "
                f"footprint ({required} = {tokens_per_checkpoint * bytes_per_token} + "
                f"{min_lookahead_shards} * {shard_bytes})."
            )

    def _get_memmap(self, entry: dict[str, Any]) -> np.memmap[Any, Any]:
        """Return a cached read-only memmap for the given ready shard entry."""
        shard_id = int(entry["shard_id"])
        with self._lock:
            if shard_id not in self._memmaps:
                shard_path = self.cache_dir / str(entry["file"])
                self._memmaps[shard_id] = np.memmap(
                    shard_path,
                    dtype=self._np_dtype,
                    mode="r",
                    shape=(int(entry["num_tokens"]),),
                )
            return self._memmaps[shard_id]

    def _refresh_cache_locked(self) -> list[dict[str, Any]]:
        """Reload manifest entries and rebuild the sorted ready-shard index under lock."""
        entries = self.manifest.load_entries()
        self._ready_entries = [entry for entry in entries if entry.get("status") == "ready"]
        self._ready_ends = [int(entry["last_token"]) for entry in self._ready_entries]
        return entries

    def _find_covering_shard(self, token_pos: int) -> dict[str, Any]:
        """Find the ready shard containing ``token_pos``, waiting if not yet produced."""
        with self._lock:
            pos = bisect.bisect_right(self._ready_ends, token_pos)
            if pos < len(self._ready_entries):
                cached = self._ready_entries[pos]
                if int(cached["first_token"]) <= token_pos:
                    return cached
        while True:
            with self._lock:
                entries = self._refresh_cache_locked()
            for entry in entries:
                if int(entry["first_token"]) <= token_pos < int(entry["last_token"]):
                    if entry.get("status") == "evicted":
                        raise RuntimeError(
                            f"Token position {token_pos} belongs to evicted shard "
                            f"{entry['shard_id']}."
                        )
                    if entry.get("status") == "ready":
                        return entry
            if self.done_path.is_file():
                raise EOFError(
                    f"Producer finished before token position {token_pos} became available."
                )
            start = time.monotonic()
            time.sleep(self.poll_seconds)
            self.stall_s += time.monotonic() - start

    def batch(self, step: int) -> Tensor:
        """Read ``(batch_size, seq_len)`` int64 tokens for ``step`` without evicting."""
        if step < 0:
            raise ValueError(f"step must be >= 0, got {step}")
        total_tokens = self.batch_size * self.seq_len
        start_token = step * total_tokens
        end_token = start_token + total_tokens
        flat = np.empty(total_tokens, dtype=np.int64)
        written = 0
        cursor = start_token
        while cursor < end_token:
            entry = self._find_covering_shard(cursor)
            shard_first = int(entry["first_token"])
            shard_last = int(entry["last_token"])
            take = min(end_token, shard_last) - cursor
            local_start = cursor - shard_first
            mm = self._get_memmap(entry)
            flat[written : written + take] = mm[local_start : local_start + take]
            written += take
            cursor += take
        return torch.from_numpy(flat).view(self.batch_size, self.seq_len)  # (B, T)

    def remaining_unconsumed_tokens(self, consumed_steps: int) -> int | None:
        """Return unconsumed tokens left once ``producer.done`` exists, else ``None``."""
        if not self.done_path.is_file():
            return None
        ready = self.manifest.ready_entries()
        if not ready:
            return 0
        final_token = max(int(entry["last_token"]) for entry in ready)
        consumed = max(0, consumed_steps) * self.batch_size * self.seq_len
        return max(0, final_token - consumed)

    def has_manifest(self) -> bool:
        """Return True iff rolling shards have been indexed in ``cache_dir``."""
        return bool(self.manifest.load_entries())

    def _snapshot_for_step(self, step: int) -> dict[str, Any] | None:
        """Select the manifest ``interleave_state`` snapshot matching consumer ``step``."""
        token_pos = max(0, int(step)) * self.batch_size * self.seq_len
        with_state = [
            entry
            for entry in self.manifest.load_entries()
            if isinstance(entry.get("interleave_state"), dict)
        ]
        if not with_state:
            return None
        chosen: dict[str, Any] | None = None
        for entry in with_state:
            if int(entry["first_token"]) <= token_pos < int(entry["last_token"]):
                chosen = entry
                break
        if chosen is None and token_pos == 0:
            chosen = with_state[0]
        if chosen is None:
            prior = [entry for entry in with_state if int(entry["last_token"]) <= token_pos]
            if prior:
                chosen = prior[-1]
        if chosen is None:
            return None
        state_name = str(chosen.get("state_filename", "interleave_state.json"))
        state: dict[str, Any] = {
            state_name: dict(chosen["interleave_state"]),
            "consumer_accurate": True,
        }
        if (
            state_name == "interleave_state_cooldown.json"
            and (self.cache_dir / "phase1.done").is_file()
        ):
            state["phase1_done"] = True
        return state

    def export_producer_state(self, step: int | None = None) -> dict[str, Any]:
        """Snapshot ``interleave_state*.json`` and ``phase1.done`` for portable checkpoints."""
        import json

        if step is not None:
            snap = self._snapshot_for_step(step)
            if snap is not None:
                return snap
        state: dict[str, Any] = {}
        for filename in ("interleave_state.json", "interleave_state_cooldown.json"):
            path = self.cache_dir / filename
            if path.is_file():
                try:
                    state[filename] = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
        if (self.cache_dir / "phase1.done").is_file():
            state["phase1_done"] = True
        return state

    def restore_producer_state(self, state: dict[str, Any]) -> None:
        """Write embedded producer state files into an empty/wiped ``cache_dir``."""
        import json

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        for filename in ("interleave_state.json", "interleave_state_cooldown.json"):
            if filename in state and isinstance(state[filename], dict):
                (self.cache_dir / filename).write_text(
                    json.dumps(state[filename], indent=2), encoding="utf-8"
                )
        if state.get("phase1_done"):
            (self.cache_dir / "phase1.done").write_text("done\n", encoding="utf-8")

    def on_checkpoint(self, next_step: int) -> int:
        """Evict ready shards strictly behind ``next_step * batch_size * seq_len``."""
        cursor = next_step * self.batch_size * self.seq_len
        evicted = 0
        evicted_ids: set[int] = set()
        with self._lock:
            for entry in self.manifest.ready_entries():
                if int(entry["last_token"]) <= cursor:
                    shard_id = int(entry["shard_id"])
                    self._memmaps.pop(shard_id, None)
                    self.manifest.mark_evicted(shard_id)
                    shard_path = self.cache_dir / str(entry["file"])
                    shard_path.unlink(missing_ok=True)
                    evicted_ids.add(shard_id)
                    evicted += 1
            if evicted_ids:
                self._ready_entries = [
                    entry for entry in self._ready_entries
                    if int(entry["shard_id"]) not in evicted_ids
                ]
                self._ready_ends = [int(entry["last_token"]) for entry in self._ready_entries]
        return evicted
