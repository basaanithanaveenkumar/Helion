"""Weighted streamer with exact token budgets, code dedup, and batch=1-safe interleaving."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import yaml

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.data.licensing.license_policy import LicensePolicy
from helion.data.packing.full_dataset_streamer import FullDatasetStreamer, SourceFactory


class WeightedDatasetStreamer(FullDatasetStreamer):
    """Streams ``stages.stable`` sequentially or interleaved with exact token budgets."""

    def __init__(
        self,
        mix_path: str | Path,
        datasets_dir: str | Path = "configs/data/datasets",
        policy: LicensePolicy | None = None,
        source_factory: SourceFactory | None = None,
    ) -> None:
        """Load mix metadata, validate weights sum to 1.0, and compute token budgets."""
        super().__init__(
            mix_path=mix_path,
            datasets_dir=datasets_dir,
            policy=policy,
            source_factory=source_factory,
        )
        raw = yaml.safe_load(self.mix_path.read_text(encoding="utf-8"))
        total_tokens = raw.get("total_tokens")
        if not isinstance(total_tokens, int) or total_tokens <= 0:
            raise ConfigSchemaError(
                f"Weighted mix config requires positive integer 'total_tokens': {self.mix_path}"
            )
        self.total_tokens = total_tokens
        self.dedup_code = bool(raw.get("dedup_code", False))
        self.interleave = bool(raw.get("interleave", False))
        self.seed = int(raw.get("seed", 42))
        max_doc_chars = raw.get("max_doc_chars")
        self.max_doc_chars = int(max_doc_chars) if max_doc_chars is not None else None
        self.weights = self._load_weights(raw["stages"]["stable"], self.mix_path)
        self.token_budgets = self._compute_budgets(self.total_tokens, self.weights)
        self._seen_code_hashes: set[bytes] = set()

    @staticmethod
    def _load_weights(stable: list[dict[str, Any]], mix_path: Path) -> list[float]:
        """Validate positive weights in ``stages.stable`` summing to 1.0 +/- 1e-6."""
        weights: list[float] = []
        for entry in stable:
            if "weight" not in entry:
                raise ConfigSchemaError(
                    f"Missing 'weight' for dataset '{entry.get('dataset')}' in {mix_path}"
                )
            weight = float(entry["weight"])
            if weight <= 0.0:
                raise ValueError(
                    f"Weight for '{entry.get('dataset')}' must be > 0, got {weight}."
                )
            weights.append(weight)
        total = sum(weights)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Weights in stages.stable must sum to 1.0 (+/-1e-6), got {total:.8f}."
            )
        return weights

    @staticmethod
    def _compute_budgets(total_tokens: int, weights: list[float]) -> list[int]:
        """Allocate integer token budgets summing exactly to ``total_tokens``."""
        budgets = [int(round(total_tokens * w)) for w in weights]
        budgets[-1] += total_tokens - sum(budgets)
        return budgets

    def _is_code_dataset(self, ds_yaml: Path) -> bool:
        """Return True if the dataset YAML declares ``domain: code``."""
        if not ds_yaml.is_file():
            return False
        raw = yaml.safe_load(ds_yaml.read_text(encoding="utf-8"))
        return isinstance(raw, dict) and str(raw.get("domain", "")).lower() == "code"

    def _iter_dataset_split(self, dataset_name: str, want_val: bool) -> Iterable[str]:
        """Yield split docs with optional code deduplication and ``max_doc_chars`` slicing."""
        ds_yaml = self.datasets_dir / f"{dataset_name}.yaml"
        dedup = self.dedup_code and not want_val and self._is_code_dataset(ds_yaml)
        for text in super()._iter_dataset_split(dataset_name, want_val):
            if dedup:
                digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
                if digest in self._seen_code_hashes:
                    continue
                self._seen_code_hashes.add(digest)
            if self.max_doc_chars is not None and not want_val and len(text) > self.max_doc_chars:
                for start in range(0, len(text), self.max_doc_chars):
                    chunk = text[start : start + self.max_doc_chars]
                    if chunk.strip():
                        yield chunk
            else:
                yield text

    def _iter_interleaved(self, want_val: bool) -> Iterator[str]:
        """Weighted round-robin across all active streams so batch=1 windows stay mixed."""
        rng = random.Random(self.seed)
        pool: list[tuple[str, Iterator[str], float]] = [
            (name, iter(self._iter_dataset_split(name, want_val)), weight)
            for name, weight in zip(self.dataset_names, self.weights, strict=True)
        ]
        while pool:
            weights = [entry[2] for entry in pool]
            idx = rng.choices(range(len(pool)), weights=weights, k=1)[0]
            name, iterator, weight = pool[idx]
            try:
                yield next(iterator)
            except StopIteration:
                pool.pop(idx)

    def build_sources(self, split: str = "train") -> list[Callable[[Path], Iterable[str]]]:
        """Return interleaved single callback (when ``interleave: true``) or sequential list."""
        if split not in ("train", "validation", "val"):
            raise ValueError(
                f"split must be 'train', 'validation', or 'val', got {split!r}."
            )
        want_val = split in ("validation", "val")
        if self.interleave and not want_val:
            def _interleaved_source(_temp_dir: Path) -> Iterable[str]:
                yield from self._iter_interleaved(want_val=False)

            _interleaved_source.max_tokens = self.total_tokens  # type: ignore[attr-defined]
            return [_interleaved_source]
        sources: list[Callable[[Path], Iterable[str]]] = []
        for name, budget in zip(self.dataset_names, self.token_budgets, strict=True):
            def _source(_temp_dir: Path, ds_name: str = name) -> Iterable[str]:
                yield from self._iter_dataset_split(ds_name, want_val)

            if not want_val:
                _source.max_tokens = budget  # type: ignore[attr-defined]
            sources.append(_source)
        return sources
