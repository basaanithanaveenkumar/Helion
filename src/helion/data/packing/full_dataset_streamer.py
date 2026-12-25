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
        self,
        mix_path: str | Path = "configs/data/mixes/pretrain.yaml",
        datasets_dir: str | Path = "configs/data/datasets",
        policy: LicensePolicy | None = None,
        source_factory: SourceFactory | None = None,
    ) -> None:
        """Load mix metadata and validate ``stages.stable`` and ``held_out_fraction``."""
        self.mix_path = Path(mix_path)
        self.datasets_dir = Path(datasets_dir)
        self.policy = policy
        self._source_factory = source_factory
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
        digest = hashlib.blake2b(
            f"{dataset_name}:{doc_index}".encode(), digest_size=8
        ).digest()
        bucket = int.from_bytes(digest, "big") / float(1 << 64)
        return bucket < held_out_fraction

    def _default_factory(self, dataset_name: str, dataset_yaml: Path) -> Iterable[dict[str, Any]]:
        """Instantiate an uncapped, license-checked ``HfTextDataset`` from YAML."""
        policy = self.policy if self.policy is not None else LicensePolicy.from_yaml()
        return HfTextDataset.from_yaml(dataset_yaml, policy=policy, max_bytes=None)

    def _iter_dataset_split(self, dataset_name: str, want_val: bool) -> Iterable[str]:
        """Yield every text document in ``dataset_name`` belonging to the requested split."""
        ds_yaml = self.datasets_dir / f"{dataset_name}.yaml"
        factory = (
            self._source_factory if self._source_factory is not None else self._default_factory
        )
        records = factory(dataset_name, ds_yaml)
        for doc_index, record in enumerate(records):
            in_val = self.is_validation_doc(dataset_name, doc_index, self.held_out_fraction)
            if in_val != want_val:
                continue
            text = record.get("text")
            if isinstance(text, str) and text.strip():
                yield text

    def build_sources(self, split: str = "train") -> list[Callable[[Path], Iterable[str]]]:
        """Return sequential ``RollingProducer`` source callbacks for ``train`` or ``val``."""
        if split not in ("train", "validation", "val"):
            raise ValueError(
                f"split must be 'train', 'validation', or 'val', got {split!r}."
            )
        want_val = split in ("validation", "val")
        sources: list[Callable[[Path], Iterable[str]]] = []
        for name in self.dataset_names:
            def _source(_temp_dir: Path, ds_name: str = name) -> Iterable[str]:
                yield from self._iter_dataset_split(ds_name, want_val)

            sources.append(_source)
        return sources
