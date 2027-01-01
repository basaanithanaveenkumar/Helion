"""Weighted streamer with token-deficit batch-level scheduling and exhaustion guards."""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import yaml

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.data.licensing.license_policy import LicensePolicy
from helion.data.packing.full_dataset_streamer import FullDatasetStreamer, SourceFactory

_VALID_EXHAUST = frozenset({"error", "repeat", "finish"})


class WeightedDatasetStreamer(FullDatasetStreamer):
    """Streams ``stages.stable`` sequentially or interleaved per sequence by token deficit."""

    def __init__(
        self,
        mix_path: str | Path,
        datasets_dir: str | Path = "configs/data/datasets",
        policy: LicensePolicy | None = None,
        source_factory: SourceFactory | None = None,
    ) -> None:
        """Load mix metadata, validate weights sum to 1.0, and compute optional token budgets."""
        super().__init__(
            mix_path=mix_path,
            datasets_dir=datasets_dir,
            policy=policy,
            source_factory=source_factory,
        )
        raw = yaml.safe_load(self.mix_path.read_text(encoding="utf-8"))
        total_tokens = raw.get("total_tokens")
        if total_tokens is not None and (not isinstance(total_tokens, int) or total_tokens <= 0):
            raise ConfigSchemaError(
                f"Weighted mix 'total_tokens' must be a positive int or null: {self.mix_path}"
            )
        self.total_tokens: int | None = total_tokens
        self.dedup_code = bool(raw.get("dedup_code", False))
        self.interleave = bool(raw.get("interleave", False))
        self.interleave_unit_tokens = int(raw.get("interleave_unit_tokens", 8192))
        if self.interleave_unit_tokens < 1:
            raise ValueError(
                f"interleave_unit_tokens must be >= 1, got {self.interleave_unit_tokens}."
            )
        default_exhaust = "finish" if self.total_tokens is None else "error"
        self.on_exhaust = str(raw.get("on_exhaust", default_exhaust)).lower()
        if self.on_exhaust not in _VALID_EXHAUST:
            raise ConfigSchemaError(
                f"on_exhaust must be one of {sorted(_VALID_EXHAUST)}, got {self.on_exhaust!r}."
            )
        self.max_repeats = int(raw.get("max_repeats", 0))
        if self.max_repeats < 0:
            raise ValueError(f"max_repeats must be >= 0, got {self.max_repeats}.")
        self.report_every_tokens = int(raw.get("report_every_tokens", 100_000_000))
        if self.report_every_tokens < 1:
            raise ValueError(f"report_every_tokens must be >= 1, got {self.report_every_tokens}.")
        self.seed = int(raw.get("seed", 42))
        self.cooldown_fraction = float(raw.get("cooldown_fraction", 0.0))
        if not 0.0 <= self.cooldown_fraction < 1.0:
            raise ValueError(
                f"cooldown_fraction must be in [0.0, 1.0), got {self.cooldown_fraction}."
            )
        self.weights = self._load_weights(raw["stages"]["stable"], self.mix_path)
        cooldown_raw = raw.get("stages", {}).get("cooldown")
        if isinstance(cooldown_raw, list) and cooldown_raw:
            self.cooldown_names: list[str] = [str(e["dataset"]) for e in cooldown_raw]
            self.cooldown_weights: list[float] = self._load_weights(cooldown_raw, self.mix_path)
        else:
            self.cooldown_names = []
            self.cooldown_weights = []
        self._shared_datasets: set[str] = set(self.dataset_names) & set(self.cooldown_names)
        self.token_budgets: list[int | None] = (
            self._compute_budgets(self.total_tokens, self.weights)
            if self.total_tokens is not None
            else [None] * len(self.weights)
        )
        self._seen_code_hashes: set[bytes] = set()
        self._dedup_lock = threading.Lock()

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
    def _compute_budgets(total_tokens: int, weights: list[float]) -> list[int | None]:
        """Allocate integer token budgets summing exactly to ``total_tokens``."""
        budgets: list[int | None] = [int(round(total_tokens * w)) for w in weights]
        allocated = sum(b for b in budgets if b is not None)
        remainder = total_tokens - allocated
        last = budgets[-1]
        assert last is not None
        budgets[-1] = last + remainder
        return budgets

    def _is_code_dataset(self, ds_yaml: Path) -> bool:
        """Return True if the dataset YAML declares ``domain: code``."""
        if not ds_yaml.is_file():
            return False
        raw = yaml.safe_load(ds_yaml.read_text(encoding="utf-8"))
        return isinstance(raw, dict) and str(raw.get("domain", "")).lower() == "code"

    def _is_in_phase(self, dataset_name: str, doc_index: int, phase: str) -> bool:
        """Deterministically partition shared datasets into disjoint 90% Phase 1 / 10% Phase 2."""
        if self.cooldown_fraction <= 0.0 or dataset_name not in self._shared_datasets:
            return True
        phase_key = f"{dataset_name}:phase:{doc_index}".encode()
        digest = hashlib.blake2b(phase_key, digest_size=8).digest()
        hash_int = int.from_bytes(digest, "big")
        bucket = hash_int / float(1 << 64)
        cutoff = 1.0 - self.cooldown_fraction
        in_cooldown = bucket >= cutoff
        return in_cooldown if phase == "cooldown" else not in_cooldown

    def _iter_dataset_split(
        self,
        dataset_name: str,
        want_val: bool,
        phase: str = "stable",
        *,
        skip_docs: int = 0,
        raw_rows_ref: list[int] | None = None,
    ) -> Iterable[str]:
        """Yield split docs for ``phase`` with raw-row hash partitioning and code dedup."""
        ds_yaml = self.datasets_dir / f"{dataset_name}.yaml"
        dedup = self.dedup_code and not want_val and self._is_code_dataset(ds_yaml)
        if self._source_factory is not None:
            records = self._source_factory(dataset_name, ds_yaml)
            start_idx = 0
        else:
            records = self._default_factory(dataset_name, ds_yaml, skip_rows=skip_docs)
            start_idx = skip_docs
        if raw_rows_ref is not None:
            raw_rows_ref[0] = start_idx
        has_raw = hasattr(records, "rows_consumed")
        for doc_index, record in enumerate(records, start=start_idx):
            if has_raw:
                raw_consumed = int(records.rows_consumed)  # type: ignore[attr-defined]
                raw_idx = raw_consumed - 1
                if raw_rows_ref is not None:
                    raw_rows_ref[0] = raw_consumed
            else:
                raw_idx = doc_index
            in_val = self.is_validation_doc(dataset_name, raw_idx, self.held_out_fraction)
            if in_val != want_val:
                continue
            if not want_val and not self._is_in_phase(dataset_name, raw_idx, phase):
                continue
            text = record.get("text")
            if not (isinstance(text, str) and text.strip()):
                continue
            if dedup:
                digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
                with self._dedup_lock:
                    if digest in self._seen_code_hashes:
                        continue
                    self._seen_code_hashes.add(digest)
            yield text

    def build_sources(self, split: str = "train") -> list[Callable[[Path], Iterable[str]]]:
        """Return per-dataset callbacks carrying deficit-scheduling and guard metadata."""
        if split not in ("train", "validation", "val"):
            raise ValueError(
                f"split must be 'train', 'validation', or 'val', got {split!r}."
            )
        want_val = split in ("validation", "val")
        sources: list[Callable[[Path], Iterable[str]]] = []
        for name, weight, budget in zip(
            self.dataset_names, self.weights, self.token_budgets, strict=True
        ):
            raw_rows_ref = [0]
            has_filters = self._has_yaml_filters(self.datasets_dir / f"{name}.yaml")

            def _source(
                _temp_dir: Path,
                skip_docs: int = 0,
                ds_name: str = name,
                ref: list[int] = raw_rows_ref,
            ) -> Iterable[str]:
                yield from self._iter_dataset_split(
                    ds_name, want_val, skip_docs=skip_docs, raw_rows_ref=ref
                )

            def _get_raw_rows(ref: list[int] = raw_rows_ref) -> int:
                return ref[0]

            _source.supports_fast_skip = self._source_factory is None  # type: ignore[attr-defined]
            _source.get_raw_rows = _get_raw_rows  # type: ignore[attr-defined]
            _source.has_filters = has_filters  # type: ignore[attr-defined]
            if not want_val:
                _source.source_name = name  # type: ignore[attr-defined]
                if budget is not None:
                    _source.max_tokens = budget  # type: ignore[attr-defined]
                if self.interleave:
                    _source.interleave_weight = weight  # type: ignore[attr-defined]
                    _source.interleave_unit_tokens = self.interleave_unit_tokens  # type: ignore[attr-defined]  # noqa: E501
                    _source.total_tokens = self.total_tokens  # type: ignore[attr-defined]
                    _source.on_exhaust = self.on_exhaust  # type: ignore[attr-defined]
                    _source.max_repeats = self.max_repeats  # type: ignore[attr-defined]
                    _source.report_every_tokens = self.report_every_tokens  # type: ignore[attr-defined]  # noqa: E501
            sources.append(_source)
        return sources

    def build_cooldown_sources(self) -> list[Callable[[Path], Iterable[str]]]:
        """Return Phase 2 cooldown callbacks (empty list when no ``stages.cooldown``)."""
        sources: list[Callable[[Path], Iterable[str]]] = []
        for name, weight in zip(self.cooldown_names, self.cooldown_weights, strict=True):
            raw_rows_ref = [0]
            has_filters = self._has_yaml_filters(self.datasets_dir / f"{name}.yaml")

            def _source(
                _temp_dir: Path,
                skip_docs: int = 0,
                ds_name: str = name,
                ref: list[int] = raw_rows_ref,
            ) -> Iterable[str]:
                yield from self._iter_dataset_split(
                    ds_name, want_val=False, phase="cooldown",
                    skip_docs=skip_docs, raw_rows_ref=ref,
                )

            def _get_raw_rows(ref: list[int] = raw_rows_ref) -> int:
                return ref[0]

            _source.supports_fast_skip = self._source_factory is None  # type: ignore[attr-defined]
            _source.get_raw_rows = _get_raw_rows  # type: ignore[attr-defined]
            _source.has_filters = has_filters  # type: ignore[attr-defined]
            _source.source_name = name  # type: ignore[attr-defined]
            if self.interleave:
                _source.interleave_weight = weight  # type: ignore[attr-defined]
                _source.interleave_unit_tokens = self.interleave_unit_tokens  # type: ignore[attr-defined]  # noqa: E501
                _source.total_tokens = self.total_tokens  # type: ignore[attr-defined]
                _source.on_exhaust = self.on_exhaust  # type: ignore[attr-defined]
                _source.max_repeats = self.max_repeats  # type: ignore[attr-defined]
                _source.report_every_tokens = self.report_every_tokens  # type: ignore[attr-defined]  # noqa: E501
                _source.state_filename = "interleave_state_cooldown.json"  # type: ignore[attr-defined]  # noqa: E501
            sources.append(_source)
        return sources
