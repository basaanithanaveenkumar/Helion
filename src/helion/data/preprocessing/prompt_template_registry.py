"""Config-driven system prompt template registry shared across SFT and RL formatters."""

from pathlib import Path
from typing import Any

import yaml

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.registry import PROCESSORS

_DEFAULT_TEMPLATES_PATH = Path("configs/data/prompt_templates.yaml")


@PROCESSORS.register("prompt_template_registry")
class PromptTemplateRegistry:
    """Resolves domain-aware default system prompts without overriding dataset-native turns."""

    def __init__(
        self,
        templates: dict[str, str],
        domain_defaults: dict[str, str] | None = None,
        rlvr_defaults: dict[str, str] | None = None,
    ) -> None:
        """Validate template mappings and default lookup tables."""
        if not templates:
            raise ConfigSchemaError("PromptTemplateRegistry requires non-empty templates.")
        cleaned: dict[str, str] = {}
        for key, value in templates.items():
            if not isinstance(key, str) or not key.strip():
                raise ConfigSchemaError(f"Template key must be non-empty string, got {key!r}.")
            if not isinstance(value, str) or not value.strip():
                raise ConfigSchemaError(f"Template '{key}' content must be a non-empty string.")
            cleaned[key.strip()] = value.strip()
        self.templates: dict[str, str] = cleaned
        self.domain_defaults: dict[str, str] = self._validate_map(
            domain_defaults or {}, "domain_defaults"
        )
        self.rlvr_defaults: dict[str, str] = self._validate_map(
            rlvr_defaults or {}, "rlvr_defaults"
        )

    def _validate_map(self, mapping: dict[str, str], field: str) -> dict[str, str]:
        """Normalize mapping keys and verify every referenced template exists."""
        result: dict[str, str] = {}
        for dom, tpl_key in mapping.items():
            norm_dom = str(dom).strip().lower()
            norm_key = str(tpl_key).strip()
            if norm_key not in self.templates:
                raise ConfigSchemaError(
                    f"{field}['{norm_dom}'] references unknown template '{norm_key}'."
                )
            result[norm_dom] = norm_key
        return result

    @classmethod
    def from_yaml(
        cls, path: str | Path = _DEFAULT_TEMPLATES_PATH
    ) -> "PromptTemplateRegistry":
        """Load and validate a prompt template registry YAML file."""
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Prompt templates YAML not found: {yaml_path}")
        raw: Any = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ConfigSchemaError(f"Prompt templates YAML must be a mapping: {yaml_path}")
        templates = raw.get("templates")
        if not isinstance(templates, dict):
            raise ConfigSchemaError(f"Prompt templates YAML missing 'templates': {yaml_path}")
        domain_defaults = raw.get("domain_defaults", {})
        rlvr_defaults = raw.get("rlvr_defaults", {})
        if not isinstance(domain_defaults, dict) or not isinstance(rlvr_defaults, dict):
            raise ConfigSchemaError(f"Default maps must be mappings in {yaml_path}.")
        return cls(
            templates=templates,
            domain_defaults=domain_defaults,
            rlvr_defaults=rlvr_defaults,
        )

    def _resolve_auto_key(
        self, domain: str, stream_type: str | None, has_thinking: bool
    ) -> str:
        """Select the best template key for ``(domain, stream_type, has_thinking)``."""
        norm_domain = domain.strip().lower()
        # Step 1: prefer RLVR-specific contract templates when verifying rollouts.
        if stream_type == "rlvr":
            if norm_domain in self.rlvr_defaults:
                return self.rlvr_defaults[norm_domain]
            if "english_thinking" in self.templates:
                return "english_thinking"
        # Step 2: honor has_thinking for English-family domains without a specialized template.
        default_key = self.domain_defaults.get(norm_domain)
        if has_thinking and default_key in (None, "english_default"):
            if "english_thinking" in self.templates:
                return "english_thinking"
        # Step 3: check domain-specific defaults for SFT, preference, and reward streams.
        if default_key is not None:
            return default_key
        # Step 4: fall back to general English template.
        if "english_default" in self.templates:
            return "english_default"
        return next(iter(self.templates))

    def resolve(
        self,
        template: str | None = "auto",
        *,
        domain: str = "english",
        stream_type: str | None = None,
        has_thinking: bool = False,
    ) -> str | None:
        """Resolve a system prompt string for ``template`` (or ``None`` if disabled)."""
        if template is None:
            return None
        key = template.strip()
        if not key:
            raise ConfigSchemaError("prompt_template must not be an empty string.")
        if key == "auto":
            chosen_key = self._resolve_auto_key(domain, stream_type, has_thinking)
            return self.templates[chosen_key]
        if key not in self.templates:
            known = sorted(self.templates)
            raise ConfigSchemaError(f"Unknown prompt_template '{key}'. Available: {known}")
        return self.templates[key]

    def ensure_system_prompt(
        self,
        messages: list[dict[str, str]],
        template: str | None = "auto",
        *,
        domain: str = "english",
        stream_type: str | None = None,
        has_thinking: bool = False,
    ) -> list[dict[str, str]]:
        """Prepend a resolved system prompt only when ``messages`` has no ``system`` turn."""
        if not messages:
            return []
        has_system = any(msg.get("role") == "system" for msg in messages)
        if has_system:
            return list(messages)
        prompt = self.resolve(
            template,
            domain=domain,
            stream_type=stream_type,
            has_thinking=has_thinking,
        )
        if not prompt:
            return list(messages)
        system_turn = {"role": "system", "content": prompt}
        return [system_turn, *messages]
