"""Record normalizer, compliance filter, and canonical validator for RL streams."""

import json
import math
from typing import Any, Literal

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.registry import PROCESSORS
from helion.data.licensing.license_filter import LicenseFilter
from helion.data.licensing.license_policy import LicensePolicy
from helion.data.preprocessing.canonical_sample_validator import CanonicalSampleValidator
from helion.data.preprocessing.prompt_template_registry import PromptTemplateRegistry
from helion.data.templates.chat_template import ChatTemplate
from helion.data.templates.chat_template_registry import ChatTemplateRegistry

VALID_RL_STREAM_TYPES: frozenset[str] = frozenset({"rlvr", "preference", "reward_model", "safety"})
_RLVR_PROMPTS = ("prompt", "problem", "problem_statement", "question", "messages")
_RLVR_TARGETS = ("ground_truth", "solution", "answer", "verification_info", "tests", "expected_answer", "verifier_target")  # noqa: E501
_PREF_PROMPTS = ("prompt", "question", "instruction", "context", "messages")
_PREF_CHOSEN, _PREF_REJECTED = ("chosen", "accepted", "preferred"), ("rejected", "dispreferred")
_RESPONSES, _RATINGS = ("response", "completion", "answer"), ("rating", "score", "label", "helpfulness", "rewards")  # noqa: E501
_SAFETY_LABELS = ("safety_label", "label", "response_label", "prompt_label", "category", "violated_categories", "safe")  # noqa: E501


@PROCESSORS.register("rl_record_formatter")
class RlRecordFormatter:
    """Normalizes raw RL records into validated canonical Helion ChatML structures."""

    def __init__(
        self, domain: str,
        rl_stream_type: Literal["rlvr", "preference", "reward_model", "safety"] = "rlvr",
        prompt_field: str | None = None, target_field: str | None = None,
        chosen_field: str | None = None, rejected_field: str | None = None,
        solve_rate_field: str | None = None, license_field: str | None = None,
        filters: dict[str, Any] | None = None, policy: LicensePolicy | None = None,
        validator: CanonicalSampleValidator | None = None,
        prompt_template: str | None = None,
        template_registry: PromptTemplateRegistry | None = None,
        chat_template: str | ChatTemplate = "helion_chatml",
        enable_thinking: bool | None = None,
    ) -> None:
        """Validate stream type, filter bounds, and optional record-level filters."""
        if rl_stream_type not in VALID_RL_STREAM_TYPES:
            raise ConfigSchemaError(f"Unknown rl_stream_type: {rl_stream_type!r}.")
        self.domain, self.rl_stream_type = domain, rl_stream_type
        self.prompt_field, self.target_field = prompt_field, target_field
        self.chosen_field, self.rejected_field = chosen_field, rejected_field
        self.solve_rate_field, self.filters = solve_rate_field, dict(filters or {})
        self.validator = validator if validator is not None else CanonicalSampleValidator()
        self.prompt_template = prompt_template
        self.enable_thinking = enable_thinking
        self.template: ChatTemplate = (
            chat_template
            if isinstance(chat_template, ChatTemplate)
            else ChatTemplateRegistry.get_default().get(chat_template)
        )
        if template_registry is not None:
            self.template_registry: PromptTemplateRegistry | None = template_registry
        elif prompt_template is not None:
            self.template_registry = PromptTemplateRegistry.from_yaml()
        else:
            self.template_registry = None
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
        is_numeric = not isinstance(raw, bool) and isinstance(raw, (int, float))
        if not is_numeric:
            raise ConfigSchemaError(f"{key} must be finite numeric in [0, 1], got {raw!r}.")
        val = float(raw)
        if not math.isfinite(val):
            raise ConfigSchemaError(f"{key} must be finite numeric in [0, 1], got {raw!r}.")
        if not 0.0 <= val <= 1.0:
            raise ConfigSchemaError(f"{key} must be finite in [0, 1], got {raw!r}.")
        return val

    def _parse_band(self, flt: dict[str, Any]) -> tuple[float | None, float | None]:
        if "min_solve_rate" not in flt and "max_solve_rate" not in flt:
            return None, None
        lo = 0.0
        if "min_solve_rate" in flt:
            lo = self._parse_rate(flt["min_solve_rate"], "min_solve_rate")
        hi = 1.0
        if "max_solve_rate" in flt:
            hi = self._parse_rate(flt["max_solve_rate"], "max_solve_rate")
        if lo > hi:
            raise ConfigSchemaError(f"min_solve_rate ({lo}) > max_solve_rate ({hi}).")
        return lo, hi

    @staticmethod
    def _parse_str_set(flt: dict[str, Any], key: str) -> frozenset[str] | None:
        if (raw := flt.get(key)) is None:
            return None
        if not isinstance(raw, (list, tuple, set)):
            raise ConfigSchemaError(f"{key} must be a list of strings, got {type(raw).__name__}.")
        return frozenset(str(x).strip().lower() for x in raw if str(x).strip())

    @staticmethod
    def _parse_model_fields(flt: dict[str, Any]) -> tuple[str, ...]:
        raw = flt.get("model_fields")
        if raw is None:
            return ("model",)
        is_seq = isinstance(raw, (list, tuple)) and bool(raw)
        all_valid = is_seq and all(isinstance(x, str) and x.strip() for x in raw)
        if not all_valid:
            raise ConfigSchemaError("model_fields must be a non-empty list of strings.")
        return tuple(x.strip() for x in raw)

    @staticmethod
    def _build_license_filter(
        lic_field: str | None, flt: dict[str, Any], policy: LicensePolicy | None
    ) -> LicenseFilter | None:
        allowed_rec = flt.get("allowed_record_licenses")
        if allowed_rec is not None and not lic_field:
            raise ConfigSchemaError("allowed_record_licenses requires license_field to be set.")
        if not lic_field:
            return None
        resolved = policy if policy is not None else LicensePolicy.from_yaml()
        allowed_set = set(allowed_rec) if allowed_rec is not None else None
        return LicenseFilter(resolved, lic_field, allowed_set)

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
    def _check_allow_deny(raw: Any, allowed: frozenset[str] | None, excluded: frozenset[str] | None) -> bool:  # noqa: E501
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
    def _extract_raw(
        record: dict[str, Any], primary: str | None, fallbacks: tuple[str, ...]
    ) -> Any:
        for key in ((primary,) + fallbacks if primary else fallbacks):
            if (val := LicenseFilter.lookup_field(record, key)) is not None:
                return val
        return None

    @staticmethod
    def _to_text(val: Any) -> str:
        if val is None:
            return ""
        if isinstance(val, str):
            return val.strip()
        if isinstance(val, (dict, list)):
            return json.dumps(val, ensure_ascii=False) if val else ""
        return str(val)

    def _to_prompt_messages(self, raw_prompt: Any) -> list[dict[str, str]]:
        if isinstance(raw_prompt, list):
            return self.validator.normalize_messages(raw_prompt)
        text = self._to_text(raw_prompt)
        return [{"role": "user", "content": text}] if text else []

    def _emit_prompt(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        if self.prompt_template is not None and self.template_registry is not None:
            messages = self.template_registry.ensure_system_prompt(
                messages,
                self.prompt_template,
                domain=self.domain,
                stream_type=self.rl_stream_type,
            )
        rendered = self.template.render_messages(
            messages,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )
        return {"domain": self.domain, "messages": messages, "prompt": rendered}

    def _format_non_rlvr(self, record: dict[str, Any]) -> dict[str, Any] | None:
        raw_p = self._extract_raw(record, self.prompt_field, _PREF_PROMPTS)
        raw_c = self._extract_raw(record, self.chosen_field, _PREF_CHOSEN)
        raw_r = self._extract_raw(record, self.rejected_field, _PREF_REJECTED)
        pair = self.validator.extract_preference_pair(raw_p, raw_c, raw_r)
        if pair is not None:
            p_msgs, chosen, rejected = pair
            ok, _ = self.validator.validate_preference(p_msgs, chosen, rejected)
            return {**self._emit_prompt(p_msgs), "chosen": chosen, "rejected": rejected} if ok else None  # noqa: E501
        if self.rl_stream_type == "preference":
            return None
        p_msgs = self._to_prompt_messages(raw_p)
        response = self._to_text(self._extract_raw(record, None, _RESPONSES))
        keys = _RATINGS if self.rl_stream_type == "reward_model" else _SAFETY_LABELS
        label = self._extract_raw(record, self.target_field, keys)
        ok, _ = self.validator.validate_reward_or_safety(p_msgs, response, label)
        if not ok:
            return None
        field = "rating" if self.rl_stream_type == "reward_model" else "safety_label"
        return {**self._emit_prompt(p_msgs), "response": response, field: label}

    def format_record(self, record: dict[str, Any]) -> dict[str, Any] | None:
        """Filter, normalize, and validate one raw RL record into canonical Helion format."""
        if not self.passes_row_filters(record) or not self.passes_difficulty_band(record):
            return None
        if self.rl_stream_type != "rlvr":
            return self._format_non_rlvr(record)
        p_msgs = self._to_prompt_messages(self._extract_raw(record, self.prompt_field, _RLVR_PROMPTS))  # noqa: E501
        target = self._to_text(self._extract_raw(record, self.target_field, _RLVR_TARGETS))
        ok, _ = self.validator.validate_rlvr(p_msgs, target)
        return {**self._emit_prompt(p_msgs), "verifier_target": target} if ok else None

    def __call__(self, record: dict[str, Any]) -> dict[str, Any] | None:
        """Alias for ``format_record``."""
        return self.format_record(record)
