"""Record normalizer, row-level compliance filter, and difficulty filter for RL streams."""

import json
import math
from typing import Any, Literal

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.registry import PROCESSORS
from helion.data.licensing.license_filter import LicenseFilter
from helion.data.licensing.license_policy import LicensePolicy

VALID_RL_STREAM_TYPES: frozenset[str] = frozenset({"rlvr", "preference", "reward_model", "safety"})
_RLVR_PROMPTS = ("prompt", "problem", "problem_statement", "question", "messages")
_RLVR_TARGETS = ("ground_truth", "solution", "answer", "verification_info", "tests", "expected_answer", "verifier_target")  # noqa: E501
_PREF_PROMPTS = ("prompt", "question", "instruction", "context")
_PREF_CHOSEN, _PREF_REJECTED = ("chosen", "accepted", "preferred"), ("rejected", "dispreferred")
_RESPONSES, _RATINGS = ("response", "completion", "answer"), ("rating", "score", "label", "helpfulness", "rewards")  # noqa: E501
_SAFETY_LABELS = ("safety_label", "label", "response_label", "prompt_label", "category", "violated_categories", "safe")  # noqa: E501


@PROCESSORS.register("rl_record_formatter")
class RlRecordFormatter:
    """Normalizes raw RL records and applies inline row and difficulty-band filters."""

    def __init__(
        self, domain: str,
        rl_stream_type: Literal["rlvr", "preference", "reward_model", "safety"] = "rlvr",
        prompt_field: str | None = None, target_field: str | None = None,
        chosen_field: str | None = None, rejected_field: str | None = None,
        solve_rate_field: str | None = None, license_field: str | None = None,
        filters: dict[str, Any] | None = None, policy: LicensePolicy | None = None,
    ) -> None:
        """Validate stream type, filter bounds, and optional record-level filters."""
        if rl_stream_type not in VALID_RL_STREAM_TYPES:
            raise ConfigSchemaError(f"Unknown rl_stream_type: {rl_stream_type!r}.")
        self.domain, self.rl_stream_type = domain, rl_stream_type
        self.prompt_field, self.target_field = prompt_field, target_field
        self.chosen_field, self.rejected_field = chosen_field, rejected_field
        self.solve_rate_field, self.filters = solve_rate_field, dict(filters or {})
        self._min_rate, self._max_rate = self._parse_band(self.filters)
        self._license_filter = self._build_license_filter(license_field, self.filters, policy)
        self._source_field = str(self.filters.get("source_field", "source"))
        self._allowed_sources = self._parse_str_set(self.filters, "allowed_sources")
        self._exclude_sources = self._parse_str_set(self.filters, "exclude_sources")
        self._model_fields = self._parse_model_fields(self.filters)
        self._allowed_models = self._parse_str_set(self.filters, "allowed_models")
        self._exclude_models = self._parse_str_set(self.filters, "exclude_models")

    @staticmethod
    def _parse_rate(raw: Any, key: str) -> float:
        """Validate one solve-rate boundary as a finite non-bool float in [0.0, 1.0]."""
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):  # noqa: E501
            raise ConfigSchemaError(f"{key} must be finite numeric in [0, 1], got {raw!r}.")
        val = float(raw)
        if not 0.0 <= val <= 1.0:
            raise ConfigSchemaError(f"{key} must be finite in [0, 1], got {raw!r}.")
        return val

    def _parse_band(self, flt: dict[str, Any]) -> tuple[float | None, float | None]:
        """Parse optional min/max solve-rate bounds and verify ordering."""
        if "min_solve_rate" not in flt and "max_solve_rate" not in flt:
            return None, None
        lo = self._parse_rate(flt["min_solve_rate"], "min_solve_rate") if "min_solve_rate" in flt else 0.0  # noqa: E501
        hi = self._parse_rate(flt["max_solve_rate"], "max_solve_rate") if "max_solve_rate" in flt else 1.0  # noqa: E501
        if lo > hi:
            raise ConfigSchemaError(f"min_solve_rate ({lo}) > max_solve_rate ({hi}).")
        return lo, hi

    @staticmethod
    def _parse_str_set(flt: dict[str, Any], key: str) -> frozenset[str] | None:
        """Parse an optional string list filter into a lowercased frozenset."""
        if (raw := flt.get(key)) is None:
            return None
        if not isinstance(raw, (list, tuple, set)):
            raise ConfigSchemaError(f"{key} must be a list of strings, got {type(raw).__name__}.")
        return frozenset(str(item).strip().lower() for item in raw if str(item).strip())

    @staticmethod
    def _parse_model_fields(flt: dict[str, Any]) -> tuple[str, ...]:
        """Parse optional ``model_fields`` list, defaulting to ``('model',)``."""
        if (raw := flt.get("model_fields")) is None:
            return ("model",)
        if not isinstance(raw, (list, tuple)) or not raw or not all(isinstance(x, str) and x.strip() for x in raw):  # noqa: E501
            raise ConfigSchemaError("model_fields must be a non-empty list of strings.")
        return tuple(x.strip() for x in raw)

    @staticmethod
    def _build_license_filter(license_field: str | None, flt: dict[str, Any], policy: LicensePolicy | None) -> LicenseFilter | None:  # noqa: E501
        """Create a ``LicenseFilter`` when record-level license filtering is configured."""
        allowed_rec = flt.get("allowed_record_licenses")
        if allowed_rec is not None and not license_field:
            raise ConfigSchemaError("allowed_record_licenses requires license_field to be set.")
        if not license_field:
            return None
        resolved = policy if policy is not None else LicensePolicy.from_yaml()
        return LicenseFilter(resolved, license_field, set(allowed_rec) if allowed_rec is not None else None)  # noqa: E501

    def passes_difficulty_band(self, record: dict[str, Any]) -> bool:
        """Return True iff no band is set or finite non-bool solve rate falls inside bounds."""
        if self._min_rate is None or self._max_rate is None:
            return True
        if not self.solve_rate_field:
            return False
        if self.solve_rate_field.endswith("*"):
            prefix = self.solve_rate_field[:-1]
            key = next((k for k in sorted(record) if isinstance(k, str) and k.startswith(prefix)), None)  # noqa: E501
            raw = record[key] if key is not None else None
        else:
            raw = LicenseFilter.lookup_field(record, self.solve_rate_field)
        if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return False
        return math.isfinite(float(raw)) and self._min_rate <= float(raw) <= self._max_rate

    @staticmethod
    def _check_allow_deny(
        raw: Any, allowed: frozenset[str] | None, excluded: frozenset[str] | None
    ) -> bool:
        """Apply strict allowlist (absent -> False) and denylist (absent -> True) rules."""
        vals: list[str] | None = None
        if isinstance(raw, str) and raw.strip():
            vals = [raw.strip().lower()]
        elif isinstance(raw, (list, tuple, set)) and raw:
            cleaned = [x.strip().lower() for x in raw if isinstance(x, str) and x.strip()]
            vals = cleaned if len(cleaned) == len(raw) else None
        if allowed is not None and (not vals or not all(v in allowed for v in vals)):
            return False
        return not (excluded is not None and vals and any(v in excluded for v in vals))

    def passes_row_filters(self, record: dict[str, Any]) -> bool:
        """Evaluate inline record license, source, and model provenance filters."""
        if self._license_filter is not None and not self._license_filter(record):
            return False
        if self._allowed_sources is not None or self._exclude_sources is not None:
            src = LicenseFilter.lookup_field(record, self._source_field)
            if not self._check_allow_deny(src, self._allowed_sources, self._exclude_sources):
                return False
        if self._allowed_models is None and self._exclude_models is None:
            return True
        return all(self._check_allow_deny(LicenseFilter.lookup_field(record, f), self._allowed_models, self._exclude_models) for f in self._model_fields)  # noqa: E501

    @staticmethod
    def _extract_raw(record: dict[str, Any], primary: str | None, fallbacks: tuple[str, ...]) -> tuple[str | None, Any]:  # noqa: E501
        """Return ``(matched_field, value)`` for the first non-None field present."""
        for key in ((primary,) + fallbacks if primary else fallbacks):
            if (val := LicenseFilter.lookup_field(record, key)) is not None:
                return key, val
        return None, None

    @staticmethod
    def _to_text(val: Any, is_messages: bool = False) -> str:
        """Convert scalar, chat-message list, or structured value to non-blank text."""
        if val is None or (isinstance(val, bool) and is_messages):
            return ""
        if isinstance(val, str):
            return val if val.strip() else ""
        if is_messages and isinstance(val, list) and val and all(isinstance(m, dict) for m in val):
            users = [m for m in val if str(m.get("role", "")).lower() == "user"]
            content = (users[0] if users else val[0]).get("content")
            if isinstance(content, str) and content.strip():
                return content
        return (json.dumps(val, ensure_ascii=False) if val else "") if isinstance(val, (dict, list)) else str(val)  # noqa: E501

    def _format_non_rlvr(self, record: dict[str, Any]) -> dict[str, Any] | None:
        """Normalize preference, reward-model, or safety records into decoupled schemas."""
        prompt = self._to_text(self._extract_raw(record, self.prompt_field, _PREF_PROMPTS)[1])
        chosen = self._to_text(self._extract_raw(record, self.chosen_field, _PREF_CHOSEN)[1])
        rejected = self._to_text(self._extract_raw(record, self.rejected_field, _PREF_REJECTED)[1])
        if not prompt:
            return None
        if chosen and rejected:
            return {"domain": self.domain, "prompt": prompt, "chosen": chosen, "rejected": rejected}
        if self.rl_stream_type == "preference":
            return None
        response = self._to_text(self._extract_raw(record, None, _RESPONSES)[1])
        keys = _RATINGS if self.rl_stream_type == "reward_model" else _SAFETY_LABELS
        val = self._extract_raw(record, self.target_field, keys)[1]
        if val is None or (isinstance(val, str) and not val.strip()):
            return None
        if self.rl_stream_type == "reward_model":
            return {"domain": self.domain, "prompt": prompt, "response": response, "rating": val} if response else None  # noqa: E501
        return {"domain": self.domain, "prompt": prompt, "response": response, "safety_label": val}

    def format_record(self, record: dict[str, Any]) -> dict[str, Any] | None:
        """Filter then normalize one raw record; return None if filtered or incomplete."""
        if not self.passes_row_filters(record) or not self.passes_difficulty_band(record):
            return None
        if self.rl_stream_type != "rlvr":
            return self._format_non_rlvr(record)
        p_key, p_raw = self._extract_raw(record, self.prompt_field, _RLVR_PROMPTS)
        prompt = self._to_text(p_raw, is_messages=(p_key == "messages"))
        target = self._to_text(self._extract_raw(record, self.target_field, _RLVR_TARGETS)[1])
        return {"domain": self.domain, "prompt": prompt, "verifier_target": target} if (prompt and target) else None  # noqa: E501

    def __call__(self, record: dict[str, Any]) -> dict[str, Any] | None:
        """Alias for ``format_record``."""
        return self.format_record(record)
