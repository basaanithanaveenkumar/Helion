"""Fast Parquet shard skipper using Hugging Face Hub footer metadata."""

from __future__ import annotations

from typing import Any

import yaml

_OTHER_SPLITS: frozenset[str] = frozenset({"validation", "val", "test", "dev"})
_NON_PARQUET_DATA: tuple[str, ...] = (".json", ".jsonl", ".json.gz", ".jsonl.gz")


def _matches_split(path: str, split: str) -> bool:
    """Return True if ``path`` matches ``split`` by directory segment or filename prefix."""
    parts = [p.lower() for p in path.split("/")]
    target, name = split.lower(), path.rsplit("/", 1)[-1].lower()
    return target in parts[:-1] or name == f"{target}.parquet" or name.startswith((f"{target}-", f"{target}_"))  # noqa: E501


def _filter_by_split(paths: list[str], split: str) -> list[str] | None:
    """Select Parquet paths matching ``split``, or return ``None`` if ambiguous."""
    if matched := [p for p in paths if _matches_split(p, split)]:
        return matched
    if split.lower() != "train" or any(_matches_split(p, s) for p in paths for s in _OTHER_SPLITS):
        return None
    return paths


def _extract_front_matter(head: str) -> str | None:
    """Extract YAML front-matter bounded by newline-anchored ``---`` fence lines."""
    norm = head.replace("\r\n", "\n")
    if not norm.startswith("---\n"):
        return None
    body = norm[4:]
    idx = body.find("\n---\n")
    return body[:idx] if idx != -1 else (body[:-4] if body.endswith("\n---") else None)


def _pq_only(paths: list[str]) -> list[str] | None:
    """Return ``.parquet`` paths from ``paths``, or ``None`` if empty or mixed with JSON(L)."""
    pq_files = [p for p in paths if p.endswith(".parquet")]
    return pq_files if (pq_files and not any(p.endswith(_NON_PARQUET_DATA) for p in paths)) else None  # noqa: E501


def _patterns_from_readme(fs: Any, repo_root: str, subset: str, split: str) -> list[str] | None:
    """Parse HF ``README.md`` YAML front-matter ``configs`` for ``(subset, split)`` globs."""
    try:
        with fs.open(f"{repo_root}/README.md", "rb") as fh:
            front = _extract_front_matter(fh.read(256 * 1024).decode("utf-8", errors="ignore"))
    except Exception:
        return None
    meta = yaml.safe_load(front) if front is not None else None
    configs = meta.get("configs") if isinstance(meta, dict) else None
    if not isinstance(configs, list):
        return None
    for cfg in configs:
        if not isinstance(cfg, dict) or cfg.get("config_name") != subset:
            continue
        df = cfg.get("data_files")
        if isinstance(df, str):
            return [df] if split == "train" else None
        if isinstance(df, dict):
            raw = df.get(split)
            return [raw] if isinstance(raw, str) else ([str(p) for p in raw] if isinstance(raw, list) and raw else None)  # noqa: E501
        if not isinstance(df, list):
            return None
        pats: list[str] = []
        for entry in df:
            if isinstance(entry, dict) and entry.get("split") == split:
                raw = entry.get("path")
                pats.extend([raw] if isinstance(raw, str) else ([str(p) for p in raw] if isinstance(raw, list) else []))  # noqa: E501
        return pats or None
    return None


def _safe_glob(fs: Any, pattern: str) -> list[str]:
    """Run ``fs.glob(pattern)`` returning ``[]`` on missing paths or I/O errors."""
    try:
        return sorted(str(p) for p in fs.glob(pattern))
    except Exception:
        return []


class ParquetShardSkipper:
    """Skips whole HF Parquet shards by reading only footer row counts via ``HfFileSystem``."""

    @staticmethod
    def _discover_shards(
        fs: Any, hf_repo: str, *, subset: str | None, data_dir: str | None,
        data_files: str | list[str] | None, split: str,
    ) -> list[str] | None:
        """Resolve unambiguous ordered ``.parquet`` shard paths for the requested slice."""
        if data_files is not None:
            return None
        repo_root = f"datasets/{hf_repo.strip('/')}"
        if subset is not None:
            if pats := _patterns_from_readme(fs, repo_root, subset, split):
                matched = sorted({p for pat in pats for p in _safe_glob(fs, f"{repo_root}/{pat.lstrip('/')}")})  # noqa: E501
                return _pq_only(matched)
            sub = subset.strip("/")
            cands = ([f"{repo_root}/{data_dir.strip('/')}"] if data_dir else []) + [
                f"{repo_root}/{sub}", f"{repo_root}/data/{sub}",
            ]
            for cand in cands:
                if pq_files := _pq_only(_safe_glob(fs, f"{cand}/**")):
                    return _filter_by_split(pq_files, split)
            return None
        prefix = f"{repo_root}/{data_dir.strip('/')}" if data_dir else repo_root
        pq_files = _pq_only(_safe_glob(fs, f"{prefix}/**"))
        return _filter_by_split(pq_files, split) if pq_files else None

    @staticmethod
    def resolve(
        hf_repo: str, skip_rows: int, *, subset: str | None = None, data_dir: str | None = None,
        data_files: str | list[str] | None = None, split: str = "train",
    ) -> tuple[list[str], int, int, int] | None:
        """Return ``(remaining_hf_uris, rem_skip, skipped_shards, skipped_rows)`` or ``None``."""
        if skip_rows <= 0:
            return None
        try:
            import pyarrow.parquet as pq
            from huggingface_hub import HfFileSystem

            fs = HfFileSystem()
            shards = ParquetShardSkipper._discover_shards(
                fs, hf_repo, subset=subset, data_dir=data_dir, data_files=data_files, split=split,
            )
            if not shards:
                return None
            skipped_shards, skipped_rows = 0, 0
            for idx, path in enumerate(shards):
                with fs.open(path, "rb") as fh:
                    meta = pq.ParquetFile(fh).metadata
                if meta is None:
                    return None
                if skipped_rows + int(meta.num_rows) <= skip_rows:
                    skipped_rows, skipped_shards = skipped_rows + int(meta.num_rows), skipped_shards + 1  # noqa: E501
                    continue
                if skipped_shards == 0:
                    return None
                return [p if p.startswith("hf://") else f"hf://{p.lstrip('/')}" for p in shards[idx:]], skip_rows - skipped_rows, skipped_shards, skipped_rows  # noqa: E501
            return ([], 0, skipped_shards, skipped_rows) if skipped_shards > 0 else None
        except Exception:
            return None
