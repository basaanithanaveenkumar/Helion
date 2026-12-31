"""Offline unit tests for ParquetShardSkipper using in-memory PyArrow Parquet buffers."""

from __future__ import annotations

import fnmatch
import io
import re

import huggingface_hub
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from helion.data.datasets.parquet_shard_skipper import ParquetShardSkipper


def _parquet_bytes(num_rows: int) -> bytes:
    """Serialize a valid in-memory Parquet file with ``num_rows`` rows."""
    table = pa.table({"text": [f"doc_{i}" for i in range(num_rows)]})
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def _match_glob(path: str, pattern: str) -> bool:
    """Match ``path`` against an HfFileSystem-style glob (including ``**``)."""
    if pattern.endswith("/**"):
        prefix = pattern[:-3].rstrip("/")
        return path.startswith(f"{prefix}/")
    if "**" in pattern:
        regex = (
            re.escape(pattern)
            .replace(r"\*\*/", "(?:.*/)?")
            .replace(r"\*\*", ".*")
            .replace(r"\*", "[^/]*")
        )
        return re.fullmatch(regex, path) is not None
    return fnmatch.fnmatchcase(path, pattern)


class _FakeHfFs:
    """Minimal in-memory HfFileSystem stub for ParquetShardSkipper tests."""

    def __init__(self, files: dict[str, bytes], *, fail_open: bool = False) -> None:
        self._files = files
        self._fail_open = fail_open

    def glob(self, pattern: str) -> list[str]:
        return sorted(p for p in self._files if _match_glob(p, pattern))

    def open(self, path: str, mode: str = "rb") -> io.BytesIO:
        del mode
        if self._fail_open:
            raise OSError("simulated HF I/O failure")
        if path not in self._files:
            raise FileNotFoundError(path)
        return io.BytesIO(self._files[path])


def test_resolve_skips_full_shards_via_footer_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skips whole Parquet shards via footer num_rows and returns remaining URIs + leftover."""
    files = {
        "datasets/org/repo/data/train-00000.parquet": _parquet_bytes(10),
        "datasets/org/repo/data/train-00001.parquet": _parquet_bytes(20),
        "datasets/org/repo/data/train-00002.parquet": _parquet_bytes(15),
    }
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", lambda: _FakeHfFs(files))

    res = ParquetShardSkipper.resolve("org/repo", skip_rows=35, split="train")
    assert res == (
        ["hf://datasets/org/repo/data/train-00002.parquet"],
        5,
        2,
        30,
    )

    exact = ParquetShardSkipper.resolve("org/repo", skip_rows=10, split="train")
    assert exact == (
        [
            "hf://datasets/org/repo/data/train-00001.parquet",
            "hf://datasets/org/repo/data/train-00002.parquet",
        ],
        0,
        1,
        10,
    )


def test_resolve_handles_skip_rows_beyond_total_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Returns ([], 0, skipped_shards, total_rows) when skip_rows reaches/exceeds all shards."""
    files = {
        "datasets/org/repo/data/train-00000.parquet": _parquet_bytes(10),
        "datasets/org/repo/data/train-00001.parquet": _parquet_bytes(20),
        "datasets/org/repo/data/train-00002.parquet": _parquet_bytes(15),
    }
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", lambda: _FakeHfFs(files))

    assert ParquetShardSkipper.resolve("org/repo", skip_rows=45) == ([], 0, 3, 45)
    assert ParquetShardSkipper.resolve("org/repo", skip_rows=200) == ([], 0, 3, 45)


def test_resolve_parses_readme_configs_yaml_for_subset_and_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parses HF README.md YAML configs: (list & dict data_files) for subset and split."""
    readme = (
        b"---\n"
        b"configs:\n"
        b"  - config_name: sample-10BT\n"
        b"    data_files:\n"
        b"      - split: train\n"
        b"        path: sample/10BT/*.parquet\n"
        b"  - config_name: code-l2\n"
        b"    data_files:\n"
        b"      py:\n"
        b"        - code/py/*.parquet\n"
        b"      cpp:\n"
        b"        - code/cpp/*.parquet\n"
        b"---\n"
        b"# Dataset card\n"
    )
    files = {
        "datasets/org/repo/README.md": readme,
        "datasets/org/repo/sample/10BT/part-0.parquet": _parquet_bytes(12),
        "datasets/org/repo/sample/10BT/part-1.parquet": _parquet_bytes(18),
        "datasets/org/repo/code/py/s0.parquet": _parquet_bytes(8),
        "datasets/org/repo/code/py/s1.parquet": _parquet_bytes(9),
        "datasets/org/repo/code/cpp/c0.parquet": _parquet_bytes(50),
    }
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", lambda: _FakeHfFs(files))

    res_list = ParquetShardSkipper.resolve(
        "org/repo", skip_rows=15, subset="sample-10BT", split="train"
    )
    assert res_list == (
        ["hf://datasets/org/repo/sample/10BT/part-1.parquet"],
        3,
        1,
        12,
    )

    res_dict = ParquetShardSkipper.resolve(
        "org/repo", skip_rows=10, subset="code-l2", split="py"
    )
    assert res_dict == (
        ["hf://datasets/org/repo/code/py/s1.parquet"],
        2,
        1,
        8,
    )


def test_resolve_returns_none_for_zero_skipped_explicit_data_files_or_io_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Returns None cleanly when skipped_shards==0, data_files is explicit, or HF I/O fails."""
    files = {
        "datasets/org/repo/data/train-00000.parquet": _parquet_bytes(10),
        "datasets/org/repo/data/train-00001.parquet": _parquet_bytes(20),
    }
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", lambda: _FakeHfFs(files))

    # Fewer rows to skip than shard 0 -> skipped_shards == 0 -> None.
    assert ParquetShardSkipper.resolve("org/repo", skip_rows=5) is None
    assert ParquetShardSkipper.resolve("org/repo", skip_rows=0) is None
    # Explicit data_files bypasses shard discovery -> None.
    assert (
        ParquetShardSkipper.resolve(
            "org/repo", skip_rows=15, data_files="data/train-*.parquet"
        )
        is None
    )

    # HF I/O failure degrades gracefully to None without raising.
    monkeypatch.setattr(
        huggingface_hub, "HfFileSystem", lambda: _FakeHfFs(files, fail_open=True)
    )
    assert ParquetShardSkipper.resolve("org/repo", skip_rows=15) is None


def test_parquet_shard_skipper_exported_from_datasets_package() -> None:
    """Review #63: ParquetShardSkipper is exported in helion.data.datasets.__all__."""
    import helion.data.datasets as datasets_pkg

    assert "ParquetShardSkipper" in datasets_pkg.__all__
    assert datasets_pkg.ParquetShardSkipper is ParquetShardSkipper


def test_resolve_front_matter_handles_literal_dashes_in_yaml_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review #63: newline-anchored front-matter ignores literal '---' inside YAML values."""
    readme = (
        b"---\r\n"
        b'description: "Contains literal --- inside YAML value"\r\n'
        b"configs:\r\n"
        b"  - config_name: clean-sub\r\n"
        b"    data_files:\r\n"
        b"      - split: train\r\n"
        b"        path: sub/*.parquet\r\n"
        b"---\r\n"
        b"# Body with --- separator\r\n"
    )
    files = {
        "datasets/org/repo/README.md": readme,
        "datasets/org/repo/sub/part-0.parquet": _parquet_bytes(10),
        "datasets/org/repo/sub/part-1.parquet": _parquet_bytes(12),
    }
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", lambda: _FakeHfFs(files))

    res = ParquetShardSkipper.resolve(
        "org/repo", skip_rows=14, subset="clean-sub", split="train"
    )
    assert res == (
        ["hf://datasets/org/repo/sub/part-1.parquet"],
        4,
        1,
        10,
    )


def test_resolve_ignores_directory_entries_from_recursive_glob(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review #63: fs.glob('**') returning directory paths alongside .parquet still resolves."""

    class _DirGlobHfFs(_FakeHfFs):
        def __init__(self, files: dict[str, bytes], dirs: list[str]) -> None:
            super().__init__(files)
            self._dirs = dirs

        def glob(self, pattern: str) -> list[str]:
            matched_dirs = [d for d in self._dirs if _match_glob(d, pattern)]
            return sorted(set(super().glob(pattern) + matched_dirs))

    readme = (
        b"---\n"
        b"configs:\n"
        b"  - config_name: nested\n"
        b"    data_files:\n"
        b"      - split: train\n"
        b"        path: sub/**\n"
        b"---\n"
    )
    files = {
        "datasets/org/repo/README.md": readme,
        "datasets/org/repo/sub/train-00000.parquet": _parquet_bytes(10),
        "datasets/org/repo/sub/train-00001.parquet": _parquet_bytes(15),
    }
    dirs = ["datasets/org/repo/sub", "datasets/org/repo/sub/empty_dir"]
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", lambda: _DirGlobHfFs(files, dirs))

    # Direct recursive glob (no subset) with directory entries returned.
    assert ParquetShardSkipper.resolve("org/repo", skip_rows=12, split="train") == (
        ["hf://datasets/org/repo/sub/train-00001.parquet"],
        2,
        1,
        10,
    )
    # README configs glob using `sub/**` with directory entries returned.
    assert ParquetShardSkipper.resolve(
        "org/repo", skip_rows=12, subset="nested", split="train"
    ) == (
        ["hf://datasets/org/repo/sub/train-00001.parquet"],
        2,
        1,
        10,
    )

    # Mixed JSONL + Parquet files under the same glob must still return None.
    mixed_files = {**files, "datasets/org/repo/sub/extra.jsonl.gz": b""}
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", lambda: _DirGlobHfFs(mixed_files, dirs))
    assert ParquetShardSkipper.resolve("org/repo", skip_rows=12, split="train") is None
    assert (
        ParquetShardSkipper.resolve("org/repo", skip_rows=12, subset="nested", split="train")
        is None
    )
