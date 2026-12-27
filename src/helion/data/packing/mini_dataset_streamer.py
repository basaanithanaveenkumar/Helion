"""Mini-dataset streamer inheriting from ``FullDatasetStreamer`` for pipeline smoke runs."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

import yaml

from helion.data.licensing.license_policy import LicensePolicy
from helion.data.packing.full_dataset_streamer import FullDatasetStreamer, SourceFactory


class MiniDatasetStreamer(FullDatasetStreamer):
    """Streams a deterministic per-dataset fraction (e.g. 5% train / 0.2% val) of every corpus."""

    def __init__(
        self,
        mix_path: str | Path = "configs/data/mixes/pretrain_mini.yaml",
        datasets_dir: str | Path = "configs/data/datasets",
        policy: LicensePolicy | None = None,
        source_factory: SourceFactory | None = None,
    ) -> None:
        """Initialize base ``FullDatasetStreamer`` and load per-dataset train fractions."""
        super().__init__(
            mix_path=mix_path,
            datasets_dir=datasets_dir,
            policy=policy,
            source_factory=source_factory,
        )
        raw = yaml.safe_load(self.mix_path.read_text(encoding="utf-8"))
        stable = raw.get("stages", {}).get("stable", [])
        self.train_fractions: dict[str, float] = {
            str(entry["dataset"]): float(entry.get("fraction", 1.0)) for entry in stable
        }

    @staticmethod
    def _doc_bucket(dataset_name: str, doc_index: int) -> float:
        """Hash ``(dataset_name, doc_index)`` deterministically into ``[0.0, 1.0)``."""
        digest = hashlib.blake2b(f"{dataset_name}:{doc_index}".encode(), digest_size=8).digest()
        return int.from_bytes(digest, "big") / float(1 << 64)

    def _iter_dataset_split(self, dataset_name: str, want_val: bool) -> Iterable[str]:
        """Yield only the configured validation or mini-train fraction for ``dataset_name``."""
        ds_yaml = self.datasets_dir / f"{dataset_name}.yaml"
        factory = (
            self._source_factory if self._source_factory is not None else self._default_factory
        )
        train_frac = self.train_fractions.get(dataset_name, 1.0)
        for doc_index, record in enumerate(factory(dataset_name, ds_yaml)):
            bucket = self._doc_bucket(dataset_name, doc_index)
            in_val = bucket < self.held_out_fraction
            if want_val:
                if not in_val:
                    continue
            elif in_val or (train_frac < 1.0 and bucket >= self.held_out_fraction + train_frac):
                continue
            text = record.get("text")
            if isinstance(text, str) and text.strip():
                yield text
