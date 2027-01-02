"""Streaming Hugging Face RL dataset with license, row, and difficulty gating."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.errors.license_violation_error import LicenseViolationError
from helion.core.registry import DATASETS
from helion.data.datasets.dataset_spec import (
    ComplianceTier,
    DatasetSpec,
    RlCategory,
    RlStreamType,
)
from helion.data.licensing.license_policy import LicensePolicy
from helion.data.preprocessing.rl_record_formatter import RlRecordFormatter

_ROW_FILTER_KEYS = (
    "allowed_record_licenses",
    "allowed_sources",
    "exclude_sources",
    "allowed_models",
    "exclude_models",
)


@DATASETS.register("hf_rl")
class RlStreamDataset:
    """Streams and normalizes Hugging Face RL records with zero local disk download."""

    _SPEC_KEYS: set[str] = {
        "name", "hf_repo", "license", "domain", "subset", "data_dir", "split",
        "builder", "data_files", "requires_hf_token", "license_field",
        "requires_attribution", "enabled", "filters", "compliance_tier",
        "rl_category", "rl_stream_type", "prompt_field", "target_field",
        "chosen_field", "rejected_field", "solve_rate_field", "prompt_template",
        "chat_template", "enable_thinking",
    }
    spec: DatasetSpec
    policy: LicensePolicy
    formatter: RlRecordFormatter
    rows_consumed: int

    def __init__(
        self, name: str, hf_repo: str, license: str, domain: str = "english",
        subset: str | None = None, data_dir: str | None = None, split: str = "train",
        builder: str | None = None, data_files: str | list[str] | None = None,
        requires_hf_token: bool = False, license_field: str | None = None,
        requires_attribution: bool = False, enabled: bool = True,
        filters: dict[str, Any] | None = None, compliance_tier: ComplianceTier = "clean",
        rl_category: RlCategory | None = None, rl_stream_type: RlStreamType = "rlvr",
        prompt_field: str | None = None, target_field: str | None = None,
        chosen_field: str | None = None, rejected_field: str | None = None,
        solve_rate_field: str | None = None, prompt_template: str | None = None,
        chat_template: str = "helion_chatml", enable_thinking: bool | None = None,
        policy: LicensePolicy | None = None,
        max_records: int | None = None, skip_rows: int = 0, allow_teacher_tos: bool = False,
    ) -> None:
        """Validate compliance tier, license policy, row-filter declarations, and bounds."""
        self.policy = policy if policy is not None else LicensePolicy.from_yaml()
        flt = dict(filters or {})
        self.spec = DatasetSpec(
            type="hf_rl", name=name, hf_repo=hf_repo, subset=subset, data_dir=data_dir,
            split=split, builder=builder, data_files=data_files,
            requires_hf_token=requires_hf_token, domain=domain, license=license,
            license_field=license_field, requires_attribution=requires_attribution,
            enabled=enabled, filters=flt, compliance_tier=compliance_tier,
            rl_category=rl_category, rl_stream_type=rl_stream_type,
            prompt_field=prompt_field, target_field=target_field,
            chosen_field=chosen_field, rejected_field=rejected_field,
            solve_rate_field=solve_rate_field, prompt_template=prompt_template,
            chat_template=chat_template, enable_thinking=enable_thinking,
        )
        self._validate_compliance(allow_teacher_tos)
        self._validate_bounds(skip_rows, max_records)
        self.skip_rows, self.max_records, self.rows_consumed = skip_rows, max_records, skip_rows
        self.formatter = RlRecordFormatter(
            domain=domain, rl_stream_type=rl_stream_type, prompt_field=prompt_field,
            target_field=target_field, chosen_field=chosen_field,
            rejected_field=rejected_field, solve_rate_field=solve_rate_field,
            license_field=license_field, filters=flt, policy=self.policy,
            prompt_template=prompt_template, chat_template=chat_template,
            enable_thinking=enable_thinking,
        )

    @staticmethod
    def _validate_bounds(skip_rows: int, max_records: int | None) -> None:
        """Raise ValueError if row skip or record cap is negative."""
        if skip_rows < 0:
            raise ValueError(f"skip_rows must be >= 0, got {skip_rows}.")
        if max_records is not None and max_records < 0:
            raise ValueError(f"max_records must be >= 0, got {max_records}.")

    def _validate_compliance(self, allow_teacher_tos: bool) -> None:
        """Enforce enabled status, license policy, teacher-ToS opt-in, and row filters."""
        if not self.spec.enabled:
            raise LicenseViolationError(
                f"Dataset '{self.spec.name}' is disabled (license='{self.spec.license}') "
                "and cannot be instantiated."
            )
        self.policy.assert_allowed([self.spec.license], source_name=self.spec.name)
        if self.spec.compliance_tier == "teacher_tos" and not allow_teacher_tos:
            raise LicenseViolationError(
                f"Dataset '{self.spec.name}' has compliance_tier='teacher_tos'; "
                "pass allow_teacher_tos=True to opt in after legal review."
            )
        if self.spec.compliance_tier == "filter_rows":
            has_filter = bool(self.spec.license_field) or any(
                self.spec.filters.get(key) is not None for key in _ROW_FILTER_KEYS
            )
            if not has_filter:
                raise ConfigSchemaError(
                    f"Dataset '{self.spec.name}' with compliance_tier='filter_rows' must "
                    "declare license_field or row filters."
                )

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        policy: LicensePolicy | None = None,
        max_records: int | None = None,
        allow_teacher_tos: bool = False,
    ) -> "RlStreamDataset":
        """Load an RL dataset YAML and instantiate a validated ``RlStreamDataset``."""
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ConfigSchemaError(f"Dataset YAML must be a mapping: {yaml_path}")
        spec = DatasetSpec(**raw)
        if not spec.hf_repo:
            raise ConfigSchemaError(f"Dataset YAML missing 'hf_repo': {yaml_path}")
        kwargs = spec.model_dump(include=cls._SPEC_KEYS)
        if kwargs["compliance_tier"] is None:
            kwargs["compliance_tier"] = "clean"
        if kwargs["rl_stream_type"] is None:
            kwargs["rl_stream_type"] = "rlvr"
        return cls(
            **kwargs,
            policy=policy,
            max_records=max_records,
            allow_teacher_tos=allow_teacher_tos,
        )

    def _build_load_kwargs(self) -> dict[str, Any]:
        """Construct keyword arguments for ``datasets.load_dataset(..., streaming=True)``."""
        kwargs: dict[str, Any] = {"split": self.spec.split, "streaming": True}
        if self.spec.subset is not None:
            kwargs["name"] = self.spec.subset
        if self.spec.data_dir is not None:
            kwargs["data_dir"] = self.spec.data_dir
        if self.spec.data_files is not None:
            kwargs["data_files"] = self.spec.data_files
        if self.spec.requires_hf_token:
            kwargs["token"] = True
        return kwargs

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Stream, filter, and normalize records without downloading shards to disk."""
        from datasets import load_dataset

        source = self.spec.builder or self.spec.hf_repo
        kwargs = self._build_load_kwargs()
        row_idx = 0
        yielded = 0
        if self.max_records == 0:
            return
        for record in load_dataset(source, **kwargs):
            if row_idx < self.skip_rows:
                row_idx += 1
                continue
            row_idx += 1
            self.rows_consumed = row_idx
            item = self.formatter.format_record(record)
            if item is None:
                continue
            yield item
            yielded += 1
            if self.max_records is not None and yielded >= self.max_records:
                break
