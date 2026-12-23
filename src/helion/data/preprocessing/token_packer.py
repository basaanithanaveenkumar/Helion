"""Offline resumable token packer writing memmap shards and manifests."""

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from helion.core.registry import PROCESSORS
from helion.data.preprocessing.window_accumulator import WindowAccumulator
from helion.data.quality.contamination_checker import ContaminationChecker
from helion.data.quality.duplicate_detector import DuplicateDetector
from helion.data.tokenization.helion_tokenizer import HelionTokenizer


@PROCESSORS.register("token_packer")
class TokenPacker:
    """Packs tokenized documents into fixed ``seq_len + 1`` windows with ``<|endoftext|>``."""

    def __init__(
        self,
        tokenizer: HelionTokenizer,
        seq_len: int = 2048,
        shard_windows: int = 4096,
        seed: int = 42,
    ) -> None:
        """Validate ``seq_len >= 1`` and ``shard_windows >= 1``."""
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}.")
        if shard_windows < 1:
            raise ValueError(f"shard_windows must be >= 1, got {shard_windows}.")
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.shard_windows = shard_windows
        self.seed = seed

    def _file_sha256(self, path: Path) -> str:
        """Return SHA-256 hex digest of a file."""
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def _tokenizer_hash(self) -> str:
        """Compute deterministic fingerprint for the active tokenizer."""
        payload = f"{self.tokenizer.vocab_size}:{self.tokenizer.special_tokens.all_tokens}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def _try_reuse_manifest(self, target_dir: Path) -> dict[str, Any] | None:
        """Return existing manifest if complete and all shard checksums match."""
        manifest_path = target_dir / "manifest.json"
        if not manifest_path.is_file():
            return None
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or not manifest.get("complete"):
            return None
        for shard in manifest.get("shards", []):
            bin_p, meta_p = target_dir / shard["bin_file"], target_dir / shard["meta_file"]
            if not (bin_p.is_file() and meta_p.is_file()):
                return None
            if (
                self._file_sha256(bin_p) != shard["bin_sha256"]
                or self._file_sha256(meta_p) != shard["meta_sha256"]
            ):
                return None
        return manifest

    def _write_shard(
        self,
        target_dir: Path,
        shard_idx: int,
        windows: list[list[int]],
        metas: list[tuple[int, int]],
        np_dtype: np.dtype[Any],
    ) -> dict[str, Any]:
        """Flush one shard (.bin + .meta.npy) and return its manifest record."""
        bin_name = f"shard_{shard_idx:05d}.bin"
        meta_name = f"shard_{shard_idx:05d}.meta.npy"
        bin_path = target_dir / bin_name
        meta_path = target_dir / meta_name
        np.asarray(windows, dtype=np_dtype).tofile(bin_path)
        np.save(meta_path, np.asarray(metas, dtype=np.int64))
        return {
            "bin_file": bin_name,
            "meta_file": meta_name,
            "num_windows": len(windows),
            "bin_sha256": self._file_sha256(bin_path),
            "meta_sha256": self._file_sha256(meta_path),
        }

    def _flush_shard(
        self,
        shards: list[dict[str, Any]],
        target_dir: Path,
        wins: list[list[int]],
        metas: list[tuple[int, int]],
        np_dtype: np.dtype[Any],
    ) -> None:
        """Write and append one shard if non-empty."""
        if wins:
            shards.append(self._write_shard(target_dir, len(shards), wins, metas, np_dtype))

    def _pack_stream(
        self,
        records: Iterable[dict[str, Any]],
        target_dir: Path,
        np_dtype: np.dtype[Any],
        dup_det: DuplicateDetector | None,
        contam: ContaminationChecker | None,
    ) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, int], dict[str, int]]:
        """Tokenize and flush all shards from ``records``."""
        eos_id = self.tokenizer.special_tokens.eos_id
        acc = WindowAccumulator(self.seq_len)
        domain_map: dict[str, int] = {}
        dom_tokens: dict[str, int] = {}
        dom_bytes: dict[str, int] = {}
        shard_wins: list[list[int]] = []
        shard_metas: list[tuple[int, int]] = []
        shards: list[dict[str, Any]] = []
        for rec in records:
            text, domain = str(rec["text"]), str(rec.get("domain", "other"))
            if dup_det is not None:
                dup_det.check(text)
            if contam is not None:
                contam.check(text)
            dom_id = domain_map.setdefault(domain, len(domain_map))
            ids = self.tokenizer.encode(text, allow_special=False) + [eos_id]
            doc_bytes = int(rec.get("num_bytes", len(text.encode("utf-8"))))
            dom_tokens[domain] = dom_tokens.get(domain, 0) + len(ids)
            dom_bytes[domain] = dom_bytes.get(domain, 0) + doc_bytes
            for win, meta in acc.add(ids, dom_id, doc_bytes / max(1, len(ids))):
                shard_wins.append(win)
                shard_metas.append(meta)
                if len(shard_wins) >= self.shard_windows:
                    self._flush_shard(shards, target_dir, shard_wins, shard_metas, np_dtype)
                    shard_wins, shard_metas = [], []
        pad_id = self.tokenizer.special_tokens.pad_id
        if not shards and not shard_wins and (p := acc.flush_padded(pad_id)):
            shard_wins, shard_metas = [p[0]], [p[1]]
        self._flush_shard(shards, target_dir, shard_wins, shard_metas, np_dtype)
        return shards, domain_map, dom_tokens, dom_bytes

    def _build_manifest(
        self,
        cache_key: str,
        mix_name: str,
        dtype_name: str,
        shards: list[dict[str, Any]],
        domain_map: dict[str, int],
        dom_tokens: dict[str, int],
        dom_bytes: dict[str, int],
        dup_det: DuplicateDetector | None,
        contam: ContaminationChecker | None,
    ) -> dict[str, Any]:
        """Assemble the completion manifest dictionary."""
        return {
            "cache_key": cache_key,
            "mix_name": mix_name,
            "tokenizer_hash": self._tokenizer_hash(),
            "vocab_size": self.tokenizer.vocab_size,
            "seq_len": self.seq_len,
            "dtype": dtype_name,
            "seed": self.seed,
            "pad_id": self.tokenizer.special_tokens.pad_id,
            "eos_id": self.tokenizer.special_tokens.eos_id,
            "domain_map": domain_map,
            "num_windows": sum(int(s["num_windows"]) for s in shards),
            "per_domain_tokens": dom_tokens,
            "per_domain_bytes": dom_bytes,
            "shards": shards,
            "duplicate_rate": dup_det.summary()["duplicate_rate"] if dup_det else 0.0,
            "contamination_rate": contam.summary()["contamination_rate"] if contam else 0.0,
            "complete": True,
        }

    def pack(
        self,
        records: Iterable[dict[str, Any]],
        output_dir: str | Path,
        cache_key: str,
        mix_name: str = "default",
        duplicate_detector: DuplicateDetector | None = None,
        contamination_checker: ContaminationChecker | None = None,
    ) -> dict[str, Any]:
        """Tokenize and pack ``records`` into resumable uint16/uint32 shards + manifest."""
        target_dir = Path(output_dir) / cache_key
        cached = self._try_reuse_manifest(target_dir)
        if cached is not None:
            return cached
        target_dir.mkdir(parents=True, exist_ok=True)
        dtype_name = "uint16" if self.tokenizer.vocab_size <= 65536 else "uint32"
        shards, domain_map, dom_tokens, dom_bytes = self._pack_stream(
            records, target_dir, np.dtype(dtype_name), duplicate_detector, contamination_checker
        )
        manifest = self._build_manifest(
            cache_key, mix_name, dtype_name, shards, domain_map, dom_tokens, dom_bytes,
            duplicate_detector, contamination_checker,
        )
        (target_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest
