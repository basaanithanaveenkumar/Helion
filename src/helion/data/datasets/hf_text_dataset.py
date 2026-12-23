"""Generic streaming Hugging Face text dataset with strict license gating."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.errors.license_violation_error import LicenseViolationError
from helion.core.registry import DATASETS
from helion.data.datasets.dataset_spec import DatasetSpec
from helion.data.licensing.license_filter import LicenseFilter
from helion.data.licensing.license_policy import LicensePolicy


@DATASETS.register("hf_text")
class HfTextDataset:
    """Streams records from a Hugging Face dataset after enforcing ``LicensePolicy``."""

    spec: DatasetSpec
    policy: LicensePolicy

    def __init__(
        self,
        name: str,
        hf_repo: str,
        license: str,
        domain: str = "english",
        subset: str | None = None,
        data_dir: str | None = None,
        split: str = "train",
        text_field: str = "text",
        license_field: str | None = None,
        requires_attribution: bool = False,
        enabled: bool = True,
        filters: dict[str, Any] | None = None,
        policy: LicensePolicy | None = None,
        max_bytes: int | None = None,
    ) -> None:
        """Validate license against ``policy`` (raising ``LicenseViolationError`` if disallowed)."""
        self.policy = policy if policy is not None else LicensePolicy.from_yaml()
        self.spec = DatasetSpec(
            type="hf_text",
            name=name,
            hf_repo=hf_repo,
            subset=subset,
            data_dir=data_dir,
            split=split,
            text_field=text_field,
            domain=domain,
            license=license,
            license_field=license_field,
            requires_attribution=requires_attribution,
            enabled=enabled,
            filters=dict(filters or {}),
        )
        if not enabled:
            raise LicenseViolationError(
                f"Dataset '{name}' is disabled (license='{license}') and cannot be instantiated."
            )
        self.policy.assert_allowed([license], source_name=name)
        self.max_bytes = max_bytes
        allowed_rec = self.spec.filters.get("allowed_record_licenses")
        self._record_filter = (
            LicenseFilter(
                policy=self.policy,
                license_field=license_field,
                allowed_override=set(allowed_rec) if allowed_rec else None,
            )
            if license_field
            else None
        )

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        policy: LicensePolicy | None = None,
        max_bytes: int | None = None,
    ) -> "HfTextDataset":
        """Load a dataset config YAML and build a license-checked ``HfTextDataset``."""
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ConfigSchemaError(f"Dataset YAML must be a mapping: {yaml_path}")
        spec = DatasetSpec(**raw)
        if not spec.hf_repo:
            raise ConfigSchemaError(f"Dataset YAML missing 'hf_repo': {yaml_path}")
        return cls(
            name=spec.name,
            hf_repo=spec.hf_repo,
            license=spec.license,
            domain=spec.domain,
            subset=spec.subset,
            data_dir=spec.data_dir,
            split=spec.split,
            text_field=spec.text_field,
            license_field=spec.license_field,
            requires_attribution=spec.requires_attribution,
            enabled=spec.enabled,
            filters=spec.filters,
            policy=policy,
            max_bytes=max_bytes,
        )

    def _passes_filters(self, record: dict[str, Any], text: str) -> bool:
        """Apply optional score, language, tier, min_chars, and per-record license filters."""
        if self._record_filter is not None and not self._record_filter(record):
            return False
        flt = self.spec.filters
        if "min_score" in flt:
            score_field = str(flt.get("score_field", "score"))
            val = record.get(score_field)
            if val is None or float(val) < float(flt["min_score"]):
                return False
        if "language" in flt:
            lang_field = str(flt.get("language_field", "language"))
            if str(record.get(lang_field, "")).lower() != str(flt["language"]).lower():
                return False
        if "allowed_tiers" in flt:
            tier_field = str(flt.get("tier_field", "tier"))
            allowed = {str(t).lower() for t in flt["allowed_tiers"]}
            if str(record.get(tier_field, "")).lower() not in allowed:
                return False
        if "min_chars" in flt and len(text) < int(flt["min_chars"]):
            return False
        return True

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Yield filtered dicts with keys text, domain, source, and num_bytes."""
        from datasets import load_dataset

        kwargs: dict[str, Any] = {"split": self.spec.split, "streaming": True}
        if self.spec.subset is not None:
            kwargs["name"] = self.spec.subset
        if self.spec.data_dir is not None:
            kwargs["data_dir"] = self.spec.data_dir
        stream = load_dataset(self.spec.hf_repo, **kwargs)
        bytes_yielded = 0
        for record in stream:
            raw_text = record.get(self.spec.text_field)
            if isinstance(raw_text, list):
                text = "\n".join(str(item) for item in raw_text)
            elif isinstance(raw_text, str):
                text = raw_text
            else:
                continue
            if not text.strip() or not self._passes_filters(record, text):
                continue
            num_bytes = len(text.encode("utf-8"))
            if self.max_bytes is not None and bytes_yielded >= self.max_bytes:
                break
            bytes_yielded += num_bytes
            yield {
                "text": text,
                "domain": self.spec.domain,
                "source": self.spec.name,
                "num_bytes": num_bytes,
            }
