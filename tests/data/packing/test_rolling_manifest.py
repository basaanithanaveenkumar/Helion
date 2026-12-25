"""Unit tests for RollingManifest."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from helion.data.packing.rolling_manifest import RollingManifest


def _make_entry(shard_id: int, size_bytes: int = 128, status: str = "ready") -> dict[str, object]:
    """Build a minimal valid manifest entry for tests."""
    return {
        "shard_id": shard_id,
        "file": f"shard_{shard_id:06d}.bin",
        "num_tokens": size_bytes // 2,
        "size_bytes": size_bytes,
        "sha256": "0" * 64,
        "first_token": shard_id * (size_bytes // 2),
        "last_token": (shard_id + 1) * (size_bytes // 2),
        "status": status,
    }


def test_empty_manifest_returns_empty_and_zero_bytes(tmp_path: Path) -> None:
    """A fresh manifest has no entries and zero ready bytes."""
    manifest = RollingManifest(tmp_path / "cache")
    assert manifest.load_entries() == []
    assert manifest.ready_entries() == []
    assert manifest.total_ready_bytes() == 0


def test_append_load_ready_and_total_bytes(tmp_path: Path) -> None:
    """Appended entries load sorted by shard_id and sum ready size_bytes."""
    manifest = RollingManifest(tmp_path)
    manifest.append(_make_entry(2, size_bytes=200))
    manifest.append(_make_entry(0, size_bytes=100))
    manifest.append(_make_entry(1, size_bytes=150, status="evicted"))

    entries = manifest.load_entries()
    assert [e["shard_id"] for e in entries] == [0, 1, 2]
    ready = manifest.ready_entries()
    assert [e["shard_id"] for e in ready] == [0, 2]
    assert manifest.total_ready_bytes() == 300


def test_mark_evicted_updates_latest_status_and_total_bytes(tmp_path: Path) -> None:
    """mark_evicted appends a tombstone so the shard leaves ready_entries."""
    manifest = RollingManifest(tmp_path)
    manifest.append(_make_entry(0, size_bytes=100))
    manifest.append(_make_entry(1, size_bytes=250))

    manifest.mark_evicted(0)

    entries = manifest.load_entries()
    assert [e["status"] for e in entries] == ["evicted", "ready"]
    assert [e["shard_id"] for e in manifest.ready_entries()] == [1]
    assert manifest.total_ready_bytes() == 250


def test_mark_evicted_unknown_shard_raises_key_error(tmp_path: Path) -> None:
    """Evicting an unknown shard_id raises KeyError."""
    manifest = RollingManifest(tmp_path)
    manifest.append(_make_entry(0))
    with pytest.raises(KeyError, match="shard_id=99"):
        manifest.mark_evicted(99)


def test_append_validates_required_keys_and_status(tmp_path: Path) -> None:
    """append rejects entries missing required keys or with invalid status."""
    manifest = RollingManifest(tmp_path)
    with pytest.raises(ValueError, match="missing required keys"):
        manifest.append({"shard_id": 0})
    with pytest.raises(ValueError, match="Invalid shard status"):
        manifest.append({"shard_id": 0, "status": "pending"})


def test_compute_sha256_matches_hashlib(tmp_path: Path) -> None:
    """compute_sha256 returns the exact hex SHA-256 digest of a file."""
    payload = b"helion-rolling-shard-payload" * 100
    target = tmp_path / "sample.bin"
    target.write_bytes(payload)

    expected = hashlib.sha256(payload).hexdigest()
    assert RollingManifest.compute_sha256(target) == expected
