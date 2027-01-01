"""Full-dataset sequential streamer producing deterministic train/val rolling sources."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import yaml

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.data.datasets.hf_text_dataset import HfTextDataset
from helion.data.licensing.license_policy import LicensePolicy

SourceFactory = Callable[[str, Path], Iterable[dict[str, Any]]]


class FullDatasetStreamer:
    """Streams 100% of every ``stages.stable`` dataset with a deterministic hash split."""

    def __init__(
        self, mix_path: str | Path = "configs/data/mixes/pretrain.yaml",
        datasets_dir: str | Path = "configs/data/datasets",
        policy: LicensePolicy | None = None, source_factory: SourceFactory | None = None,
    ) -> None:
        """Load mix metadata and validate ``stages.stable`` and ``held_out_fraction``."""
        self.mix_path, self.datasets_dir = Path(mix_path), Path(datasets_dir)
        self.policy, self._source_factory = policy, source_factory
        self.dataset_names, self.held_out_fraction = self._load_mix(self.mix_path)

    @staticmethod
    def _load_mix(mix_path: Path) -> tuple[list[str], float]:
        """Parse dataset names and ``held_out_fraction`` from a mix YAML file."""
        if not mix_path.is_file():
            raise FileNotFoundError(f"Data mix config not found: {mix_path}")
        raw = yaml.safe_load(mix_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ConfigSchemaError(f"Data mix config must be a YAML mapping: {mix_path}")
        stable = raw.get("stages", {}).get("stable")
        if not isinstance(stable, list) or not stable:
            raise ConfigSchemaError(f"Data mix config missing non-empty stages.stable: {mix_path}")
        names = [str(entry["dataset"]) for entry in stable]
        val_cfg = raw.get("validation", {})
        held_out = float(val_cfg.get("held_out_fraction", 0.02))
        if not 0.0 <= held_out < 1.0:
            raise ValueError(f"held_out_fraction must be in [0.0, 1.0), got {held_out}.")
        return names, held_out

    @staticmethod
    def is_validation_doc(dataset_name: str, doc_index: int, held_out_fraction: float) -> bool:
        """Deterministically assign ``(dataset_name, doc_index)`` to validation or train."""
        if held_out_fraction <= 0.0:
            return False
        if held_out_fraction >= 1.0:
            return True
        digest = hashlib.blake2b(f"{dataset_name}:{doc_index}".encode(), digest_size=8).digest()
        return (int.from_bytes(digest, "big") / float(1 << 64)) < held_out_fraction

    @staticmethod
    def _has_yaml_filters(ds_yaml: Path) -> bool:
        """Return True if dataset YAML declares non-empty ``filters`` or ``license_field``."""
        if not ds_yaml.is_file():
            return False
        raw = yaml.safe_load(ds_yaml.read_text(encoding="utf-8"))
        return isinstance(raw, dict) and bool(raw.get("filters") or raw.get("license_field"))

    def _default_factory(
        self, dataset_name: str, dataset_yaml: Path, skip_rows: int = 0
    ) -> Iterable[dict[str, Any]]:
        """Instantiate an uncapped, license-checked ``HfTextDataset`` from YAML."""
        policy = self.policy if self.policy is not None else LicensePolicy.from_yaml()
        return HfTextDataset.from_yaml(dataset_yaml, policy=policy, max_bytes=None, skip_rows=skip_rows)  # noqa: E501

    def _iter_dataset_split_from(
        self, dataset_name: str, want_val: bool, *, skip_docs: int = 0,
        raw_rows_ref: list[int] | None = None,
    ) -> Iterable[str]:
        """Yield split docs for ``dataset_name`` using raw HF row indices when available."""
        ds_yaml = self.datasets_dir / f"{dataset_name}.yaml"
        records, start_idx = (
            (self._source_factory(dataset_name, ds_yaml), 0)
            if self._source_factory is not None
            else (self._default_factory(dataset_name, ds_yaml, skip_rows=skip_docs), skip_docs)
        )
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
            if self.is_validation_doc(dataset_name, raw_idx, self.held_out_fraction) != want_val:
                continue
            text = record.get("text")
            if isinstance(text, str) and text.strip():
                yield text

    def _iter_dataset_split(self, dataset_name: str, want_val: bool) -> Iterable[str]:
        """Yield every text document in ``dataset_name`` belonging to the requested split."""
        yield from self._iter_dataset_split_from(dataset_name, want_val, skip_docs=0)

    def build_sources(self, split: str = "train") -> list[Callable[[Path], Iterable[str]]]:
        """Return sequential ``RollingProducer`` source callbacks for ``train`` or ``val``."""
        if split not in ("train", "validation", "val"):
            raise ValueError(f"split must be 'train', 'validation', or 'val', got {split!r}.")
        want_val = split in ("validation", "val")
        is_base = type(self)._iter_dataset_split is FullDatasetStreamer._iter_dataset_split
        can_fast_skip = self._source_factory is None and is_base
        sources: list[Callable[[Path], Iterable[str]]] = []
        for name in self.dataset_names:
            raw_rows_ref = [0]
            has_filters = self._has_yaml_filters(self.datasets_dir / f"{name}.yaml")

            def _source(
                _temp_dir: Path, skip_docs: int = 0, ds_name: str = name,
                ref: list[int] = raw_rows_ref,
            ) -> Iterable[str]:
                if is_base:
                    yield from self._iter_dataset_split_from(
                        ds_name, want_val, skip_docs=skip_docs if can_fast_skip else 0,
                        raw_rows_ref=ref,
                    )
                else:
                    yield from self._iter_dataset_split(ds_name, want_val)

            def _get_raw_rows(ref: list[int] = raw_rows_ref) -> int:
                return ref[0]

            _source.supports_fast_skip = can_fast_skip  # type: ignore[attr-defined]
            _source.get_raw_rows = _get_raw_rows  # type: ignore[attr-defined]
            _source.has_filters = has_filters  # type: ignore[attr-defined]
            sources.append(_source)
        return sources
