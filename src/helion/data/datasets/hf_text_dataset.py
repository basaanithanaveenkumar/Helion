"""Generic streaming Hugging Face text dataset with strict license gating."""

import fnmatch
import gzip
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import yaml
from loguru import logger

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.errors.license_violation_error import LicenseViolationError
from helion.core.registry import DATASETS
from helion.data.datasets.dataset_spec import DatasetSpec
from helion.data.datasets.parquet_shard_skipper import ParquetShardSkipper
from helion.data.licensing.license_filter import LicenseFilter
from helion.data.licensing.license_policy import LicensePolicy
from helion.data.preprocessing.chat_message_formatter import ChatMessageFormatter
from helion.data.quality.english_filter import EnglishFilter
from helion.data.quality.repeated_ngram_filter import RepeatedNgramFilter

_MAX_JSONL_LINE_BYTES = 16 * 1024 * 1024
_JSONL_SUFFIXES = (".json", ".jsonl", ".json.gz", ".jsonl.gz")


@DATASETS.register("hf_text")
class HfTextDataset:
    """Streams records from a Hugging Face dataset after enforcing ``LicensePolicy``."""

    _SPEC_KEYS = frozenset({
        "name", "hf_repo", "license", "domain", "subset", "data_dir", "split",
        "text_field", "builder", "data_files", "requires_hf_token", "license_field",
        "requires_attribution", "enabled", "compliance_tier", "sft_category",
        "has_thinking", "message_format", "prompt_template", "chat_template",
        "enable_thinking", "filters",
    })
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
        text_field: str | list[str] = "text",
        builder: str | None = None,
        data_files: str | list[str] | None = None,
        requires_hf_token: bool = False,
        license_field: str | None = None,
        requires_attribution: bool = False,
        enabled: bool = True,
        compliance_tier: Literal["clean", "filter_rows", "gated", "teacher_tos"] = "clean",
        sft_category: str | None = None,
        has_thinking: bool = False,
        message_format: Literal[
            "text", "messages", "conversations", "prompt_response", "auto"
        ] = "text",
        prompt_template: str | None = None,
        chat_template: str = "helion_chatml",
        enable_thinking: bool | None = None,
        filters: dict[str, Any] | None = None,
        policy: LicensePolicy | None = None,
        max_bytes: int | None = None,
        skip_rows: int = 0,
    ) -> None:
        """Validate license against ``policy`` (raising ``LicenseViolationError`` if disallowed)."""
        self.policy = policy if policy is not None else LicensePolicy.from_yaml()
        self.spec = DatasetSpec(
            type="hf_text", name=name, hf_repo=hf_repo, subset=subset, data_dir=data_dir,
            split=split, text_field=text_field, builder=builder, data_files=data_files,
            requires_hf_token=requires_hf_token, domain=domain, license=license,
            license_field=license_field, requires_attribution=requires_attribution,
            enabled=enabled, compliance_tier=compliance_tier, sft_category=sft_category,
            has_thinking=has_thinking, message_format=message_format,
            prompt_template=prompt_template, chat_template=chat_template,
            enable_thinking=enable_thinking, filters=dict(filters or {}),
        )
        self._validate_spec()
        if skip_rows < 0:
            raise ValueError(f"skip_rows must be >= 0, got {skip_rows}.")
        self.max_bytes, self.skip_rows, self.rows_consumed = max_bytes, skip_rows, skip_rows
        self._init_filters()

    def _init_filters(self) -> None:
        """Build optional record license, English, n-gram, and chat formatter helpers."""
        allowed_rec = self.spec.filters.get("allowed_record_licenses")
        override = set(allowed_rec) if allowed_rec else None
        lic_field = self.spec.license_field
        self._record_filter = LicenseFilter(self.policy, lic_field, override) if lic_field else None
        self._english_filter = EnglishFilter() if self.spec.filters.get("english_only") else None
        max_rep = self.spec.filters.get("max_ngram_repeats")
        self._ngram_filter = RepeatedNgramFilter(max_repeats=int(max_rep)) if max_rep else None
        self._chat_formatter = (
            ChatMessageFormatter(
                prompt_template=self.spec.prompt_template,
                domain=self.spec.domain,
                has_thinking=self.spec.has_thinking,
                chat_template=self.spec.chat_template,
                enable_thinking=self.spec.enable_thinking,
            )
            if self.spec.message_format != "text"
            else None
        )

    def _validate_spec(self) -> None:
        """Enforce enabled flag, policy license check, and mixed-permissive row gating."""
        if not self.spec.enabled:
            raise LicenseViolationError(
                f"Dataset '{self.spec.name}' is disabled (license='{self.spec.license}') "
                "and cannot be instantiated."
            )
        has_lic_field = bool(self.spec.license_field and self.spec.license_field.strip())
        norm_lic = self.policy.normalize(self.spec.license)
        if norm_lic == "mixed-permissive" and not has_lic_field:
            raise ConfigSchemaError(
                f"Dataset '{self.spec.name}' uses license='mixed-permissive' "
                "without a required 'license_field' for row-level filtering."
            )
        if self.spec.filters.get("allowed_record_licenses") and not has_lic_field:
            raise ConfigSchemaError(
                f"Dataset '{self.spec.name}' specifies 'filters.allowed_record_licenses' "
                "without a required 'license_field'."
            )
        self.policy.assert_allowed([self.spec.license], source_name=self.spec.name)

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        policy: LicensePolicy | None = None,
        max_bytes: int | None = None,
        skip_rows: int = 0,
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
            **spec.model_dump(include=set(cls._SPEC_KEYS)),
            policy=policy,
            max_bytes=max_bytes,
            skip_rows=skip_rows,
        )

    def _passes_source_filters(self, record: dict[str, Any]) -> bool:
        """Apply optional ``allowed_sources`` and ``exclude_sources`` row filters."""
        flt = self.spec.filters
        if "allowed_sources" not in flt and "exclude_sources" not in flt:
            return True
        src_val = LicenseFilter.lookup_field(record, str(flt.get("source_field", "source")))
        norm = str(src_val or "").lower()
        if "allowed_sources" in flt:
            allowed = {str(s).lower() for s in flt["allowed_sources"]}
            if norm not in allowed:
                return False
        return not (
            "exclude_sources" in flt and norm in {str(s).lower() for s in flt["exclude_sources"]}
        )

    def _passes_filters(self, record: dict[str, Any], text: str) -> bool:
        """Apply optional score, language, tier, source, min_chars, and license filters."""
        if self._record_filter is not None and not self._record_filter(record):
            return False
        flt = self.spec.filters
        if "min_score" in flt:
            val = LicenseFilter.lookup_field(record, str(flt.get("score_field", "score")))
            if val is None or float(val) < float(flt["min_score"]):
                return False
        if "language" in flt:
            val = LicenseFilter.lookup_field(record, str(flt.get("language_field", "language")))
            if str(val or "").lower() != str(flt["language"]).lower():
                return False
        if "allowed_tiers" in flt:
            val = LicenseFilter.lookup_field(record, str(flt.get("tier_field", "tier")))
            allowed = {str(t).lower() for t in flt["allowed_tiers"]}
            if str(val or "").lower() not in allowed:
                return False
        if not self._passes_source_filters(record):
            return False
        if self._english_filter is not None and not self._english_filter(record, text):
            return False
        if self._ngram_filter is not None and not self._ngram_filter(text):
            return False
        return not ("min_chars" in flt and len(text) < int(flt["min_chars"]))

    def _format_record(self, record: dict[str, Any]) -> dict[str, Any] | None:
        """Extract text, apply filters, and format a yielded dataset dict (or None)."""
        if self._chat_formatter is not None:
            text = self._chat_formatter.format_record(
                record, message_format=self.spec.message_format, text_field=self.spec.text_field
            )
        elif isinstance(self.spec.text_field, list):
            parts = [str(record[k]) for k in self.spec.text_field if record.get(k)]
            text = "\n\n".join(parts)
        else:
            raw_text = record.get(self.spec.text_field)
            text = "\n".join(str(x) for x in raw_text) if isinstance(raw_text, list) else (raw_text if isinstance(raw_text, str) else "")  # noqa: E501
        if not text.strip() or not self._passes_filters(record, text):
            return None
        return {
            "text": text, "domain": self.spec.domain,
            "source": self.spec.name, "num_bytes": len(text.encode("utf-8")),
        }

    # HF `datasets` infers Arrow schemas from the first JSON chunk. If an optional
    # nested field is all-null in that chunk, PyArrow locks its type to `null` and
    # crashes later with `TypeError: Couldn't cast array ... to null` (or hits
    # `ArrowInvalid: CAPACITY` on oversized lines). We fall back to streaming Python
    # `json.loads` to avoid Arrow schema inference, while re-raising unrelated errors.
    @staticmethod
    def _is_arrow_json_error(exc: Exception) -> bool:
        """Return True for PyArrow JSON errors recoverable via streaming ``json.loads``."""
        msg = str(exc)
        is_capacity = type(exc).__name__ == "ArrowInvalid" and "CAPACITY" in msg
        is_schema_cast = isinstance(exc, TypeError) and "Couldn't cast array" in msg
        return is_capacity or is_schema_cast

    def _iter_jsonl_fallback(
        self, bytes_yielded: int, skip_rows: int = 0
    ) -> Iterator[dict[str, Any]]:
        """Stream JSON/JSONL(.gz) shards via ``json.loads`` to bypass Arrow JSON errors."""
        from huggingface_hub import HfFileSystem

        fs = HfFileSystem(token=True) if self.spec.requires_hf_token else HfFileSystem()
        prefix = f"datasets/{self.spec.hf_repo}"
        if self.spec.data_dir:
            prefix = f"{prefix}/{self.spec.data_dir.strip('/')}"
        paths = sorted(p for p in fs.glob(f"{prefix}/**") if p.endswith(_JSONL_SUFFIXES))
        if globs := self.spec.filters.get("shard_globs"):
            pats = [str(g) for g in globs]
            paths = [p for p in paths if any(fnmatch.fnmatch(p.rsplit("/", 1)[-1], g) for g in pats)]  # noqa: E501
        if not paths:
            raise ValueError(f"No JSON/JSONL shards found under '{prefix}' for fallback.")
        skipped = 0
        row_idx = 0
        for path in paths:
            with fs.open(path, "rb") as raw_fh:
                stream_fh = gzip.GzipFile(fileobj=raw_fh) if path.endswith(".gz") else raw_fh
                for line in stream_fh:
                    if not line.strip() or len(line) > _MAX_JSONL_LINE_BYTES:
                        skipped += 1 if len(line) > _MAX_JSONL_LINE_BYTES else 0
                        continue
                    # Fast-skip already-consumed JSON object lines without full json.loads.
                    if row_idx < skip_rows:
                        if not line.lstrip().startswith(b"{"):
                            try:
                                if not isinstance(json.loads(line), dict):
                                    continue
                            except json.JSONDecodeError:
                                skipped += 1
                                continue
                        row_idx += 1
                        if row_idx % 50_000 == 0:
                            logger.info(
                                f"[{self.spec.name}] Skipping rows: {row_idx:,}/{skip_rows:,}..."
                            )
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        skipped += 1
                        continue
                    if not isinstance(record, dict):
                        continue
                    row_idx += 1
                    self.rows_consumed = row_idx
                    if (item := self._format_record(record)) is None:
                        continue
                    if self.max_bytes is not None and bytes_yielded >= self.max_bytes:
                        return
                    bytes_yielded += item["num_bytes"]
                    yield item
        if skipped:
            logger.warning(f"[{self.spec.name}] JSONL fallback skipped {skipped} bad/oversized lines.")  # noqa: E501

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Yield filtered dicts with keys text, domain, source, and num_bytes."""
        from datasets import load_dataset

        kwargs: dict[str, Any] = {"split": self.spec.split, "streaming": True}
        if self.spec.requires_hf_token:
            kwargs["token"] = True
        if self.spec.subset is not None:
            kwargs["name"] = self.spec.subset
        if self.spec.data_dir is not None:
            kwargs["data_dir"] = self.spec.data_dir
        bytes_yielded = 0
        if self.spec.filters.get("shard_globs"):
            yield from self._iter_jsonl_fallback(bytes_yielded, skip_rows=self.skip_rows)
            return
        source = self.spec.builder or self.spec.hf_repo
        if self.spec.data_files is not None:
            kwargs["data_files"] = self.spec.data_files
        base_rows = 0
        target_skip = self.skip_rows
        if self.skip_rows > 0 and self.spec.hf_repo and self.spec.builder in (None, "parquet"):
            resolved = ParquetShardSkipper.resolve(
                self.spec.hf_repo,
                self.skip_rows,
                subset=self.spec.subset,
                data_dir=self.spec.data_dir,
                data_files=self.spec.data_files,
                split=self.spec.split,
            )
            if resolved is not None:
                rem_files, rem_skip, skipped_shards, skipped_rows = resolved
                logger.info(
                    f"[{self.spec.name}] Fast-skipped {skipped_shards} Parquet shard(s) "
                    f"({skipped_rows:,} rows) via footer metadata; "
                    f"{rem_skip:,} rows remaining in target shard."
                )
                base_rows = skipped_rows
                target_skip = rem_skip
                self.rows_consumed = skipped_rows
                if not rem_files:
                    return
                source = "parquet"
                kwargs = {"data_files": rem_files, "split": "train", "streaming": True}
        row_idx = 0
        try:
            for record in load_dataset(source, **kwargs):
                if row_idx < target_skip:
                    row_idx += 1
                    if row_idx % 50_000 == 0:
                        logger.info(
                            f"[{self.spec.name}] Skipping rows: {row_idx:,}/{target_skip:,}..."
                        )
                    continue
                row_idx += 1
                self.rows_consumed = base_rows + row_idx
                if (item := self._format_record(record)) is None:
                    continue
                if self.max_bytes is not None and bytes_yielded >= self.max_bytes:
                    break
                bytes_yielded += item["num_bytes"]
                yield item
        except Exception as exc:
            if not self._is_arrow_json_error(exc):
                raise
            logger.warning(
                f"[{self.spec.name}] PyArrow JSON error hit ({type(exc).__name__}: {exc}); "
                f"falling back to streaming Python json.loads at row_idx={base_rows + row_idx}."
            )
            yield from self._iter_jsonl_fallback(
                bytes_yielded, skip_rows=max(self.skip_rows, base_rows + row_idx)
            )
