"""Append-only, file-locked JSONL manifest for rolling token shards."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from loguru import logger

_VALID_STATUSES = frozenset({"ready", "evicted"})
_REQUIRED_KEYS = frozenset({"shard_id", "status"})
_READY_REQUIRED_KEYS = frozenset({"size_bytes", "file", "num_tokens", "first_token", "last_token"})
_HASH_CHUNK_BYTES = 1024 * 1024


class RollingManifest:
    """Manages ``manifest.jsonl`` tracking rolling token-shard lifecycle."""

    def __init__(self, cache_dir: str | Path) -> None:
        """Initialize the manifest handle and ensure ``cache_dir`` exists."""
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.cache_dir / "manifest.jsonl"

    @staticmethod
    def compute_sha256(path: Path) -> str:
        """Return the hexadecimal SHA-256 digest of ``path``."""
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(_HASH_CHUNK_BYTES), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _append_locked(fh: Any, entry: dict[str, Any]) -> None:
        """Write one JSONL record and fsync while caller holds ``LOCK_EX``."""
        payload = json.dumps(entry, sort_keys=True) + "\n"
        fh.seek(0, os.SEEK_END)
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())

    @staticmethod
    def _parse_latest(fh: Any, manifest_path: Path) -> dict[int, dict[str, Any]]:
        """Read JSONL lines and keep only the latest record per ``shard_id``."""
        latest: dict[int, dict[str, Any]] = {}
        fh.seek(0)
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Corrupt JSON in manifest {manifest_path} at line {line_no}: {exc}"
                ) from exc
            latest[int(record["shard_id"])] = record
        return latest

    def append(self, entry: dict[str, Any]) -> None:
        """Atomically append a validated shard record to ``manifest.jsonl``."""
        missing = _REQUIRED_KEYS - entry.keys()
        if missing:
            raise ValueError(f"Manifest entry missing required keys: {sorted(missing)}")
        status = str(entry["status"])
        if status not in _VALID_STATUSES:
            raise ValueError(f"Invalid shard status {status!r}; expected {sorted(_VALID_STATUSES)}")
        if status == "ready":
            ready_missing = _READY_REQUIRED_KEYS - entry.keys()
            if ready_missing:
                raise ValueError(
                    f"Ready manifest entry missing required keys: {sorted(ready_missing)}"
                )
        with self.manifest_path.open("a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                self._append_locked(fh, entry)
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        logger.debug("Manifest recorded shard {} status={}", entry["shard_id"], status)

    def mark_evicted(self, shard_id: int) -> None:
        """Append an ``evicted`` tombstone record for ``shard_id``."""
        with self.manifest_path.open("a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                latest = self._parse_latest(fh, self.manifest_path)
                if shard_id not in latest:
                    raise KeyError(f"Cannot evict unknown shard_id={shard_id}")
                evicted = dict(latest[shard_id])
                evicted["status"] = "evicted"
                self._append_locked(fh, evicted)
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        logger.debug("Manifest marked shard {} evicted", shard_id)

    def load_entries(self) -> list[dict[str, Any]]:
        """Return the latest record for each ``shard_id``, sorted ascending."""
        if not self.manifest_path.is_file():
            return []
        with self.manifest_path.open("r", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
            try:
                latest = self._parse_latest(fh, self.manifest_path)
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return [latest[key] for key in sorted(latest)]

    def ready_entries(self) -> list[dict[str, Any]]:
        """Return all shards whose latest status is ``'ready'``."""
        return [entry for entry in self.load_entries() if entry.get("status") == "ready"]

    def total_ready_bytes(self) -> int:
        """Return total ``size_bytes`` across all currently ready shards."""
        return sum(int(entry["size_bytes"]) for entry in self.ready_entries())
