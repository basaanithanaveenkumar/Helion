"""Registry loading declarative LLaMA-Factory-inspired chat templates from YAML."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.registry import PROCESSORS
from helion.data.templates.chat_template import ChatTemplate
from helion.data.templates.template_slot import TemplateSlot

DEFAULT_CHAT_TEMPLATES_PATH = Path("configs/data/chat_templates.yaml")


@PROCESSORS.register("chat_template_registry")
class ChatTemplateRegistry:
    """Loads, validates, and resolves named ``ChatTemplate`` definitions."""

    def __init__(
        self,
        templates: dict[str, ChatTemplate],
        default_template: str = "helion_chatml",
    ) -> None:
        """Validate template map and verify ``default_template`` exists."""
        if not templates:
            raise ConfigSchemaError("ChatTemplateRegistry requires at least one template.")
        if default_template not in templates:
            raise ConfigSchemaError(
                f"default_template '{default_template}' not found in {sorted(templates)}."
            )
        self._templates: dict[str, ChatTemplate] = dict(templates)
        self.default_template = default_template

    @staticmethod
    def _build_slot(spec: Any, specials: frozenset[str], field: str) -> TemplateSlot:
        if not isinstance(spec, dict) or not isinstance(spec.get("parts"), list):
            raise ConfigSchemaError(f"Template slot '{field}' must be a mapping with 'parts'.")
        return TemplateSlot(parts=tuple(str(p) for p in spec["parts"]), special_tokens=specials)

    @classmethod
    def _build_template(cls, name: str, spec: dict[str, Any]) -> ChatTemplate:
        specials = frozenset(str(tok) for tok in spec.get("special_tokens", ()))
        stop_words = tuple(str(w) for w in spec.get("stop_words", ("<|im_end|>", "<|endoftext|>")))
        thought = spec.get("thought_words", ["<think>", "</think>"])
        tool = spec.get("tool_words", ["<tool_call>", "</tool_call>"])
        resp = spec.get("tool_response_words", ["<tool_response>", "</tool_response>"])
        if len(thought) != 2 or len(tool) != 2 or len(resp) != 2:
            raise ConfigSchemaError(f"Template '{name}' tag pairs must have length 2.")
        return ChatTemplate(
            name=name,
            format_system=cls._build_slot(spec.get("format_system"), specials, "format_system"),
            format_user=cls._build_slot(spec.get("format_user"), specials, "format_user"),
            format_assistant_header=cls._build_slot(
                spec.get("format_assistant_header"), specials, "format_assistant_header"
            ),
            format_assistant_tail=cls._build_slot(
                spec.get("format_assistant_tail"), specials, "format_assistant_tail"
            ),
            format_tool=cls._build_slot(spec.get("format_tool"), specials, "format_tool"),
            stop_words=stop_words,
            thought_words=(str(thought[0]), str(thought[1])),
            tool_words=(str(tool[0]), str(tool[1])),
            tool_response_words=(str(resp[0]), str(resp[1])),
            special_tokens=specials,
            enable_thinking=bool(spec.get("enable_thinking", True)),
            no_think_prefix=str(spec.get("no_think_prefix", "")),
            strip_prior_thinking=bool(spec.get("strip_prior_thinking", True)),
            default_system=spec.get("default_system"),
        )

    @classmethod
    def _resolve_inheritance(cls, raw_templates: dict[str, Any]) -> dict[str, dict[str, Any]]:
        resolved: dict[str, dict[str, Any]] = {}

        def _expand(key: str, seen: set[str]) -> dict[str, Any]:
            if key in resolved:
                return resolved[key]
            if key in seen:
                raise ConfigSchemaError(f"Circular base inheritance in chat template '{key}'.")
            entry = raw_templates.get(key)
            if not isinstance(entry, dict):
                raise ConfigSchemaError(f"Chat template '{key}' must be a mapping.")
            base_name = entry.get("base")
            merged: dict[str, Any] = {}
            if base_name is not None:
                if base_name not in raw_templates:
                    raise ConfigSchemaError(
                        f"Chat template '{key}' references unknown base '{base_name}'."
                    )
                merged.update(_expand(str(base_name), seen | {key}))
            for field, value in entry.items():
                if field != "base":
                    merged[field] = value
            resolved[key] = merged
            return merged

        for name in raw_templates:
            _expand(name, set())
        return resolved

    @classmethod
    def from_yaml(
        cls, path: str | Path = DEFAULT_CHAT_TEMPLATES_PATH
    ) -> "ChatTemplateRegistry":
        """Load and validate a chat template registry from YAML."""
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Chat templates YAML not found: {yaml_path}")
        raw: Any = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("templates"), dict):
            raise ConfigSchemaError(f"Invalid chat templates YAML mapping: {yaml_path}")
        merged = cls._resolve_inheritance(raw["templates"])
        templates = {name: cls._build_template(name, spec) for name, spec in merged.items()}
        default_name = str(raw.get("default_template", next(iter(templates))))
        return cls(templates=templates, default_template=default_name)

    @classmethod
    @lru_cache(maxsize=1)
    def get_default(cls) -> "ChatTemplateRegistry":
        """Load and cache the default repository chat template registry."""
        return cls.from_yaml(DEFAULT_CHAT_TEMPLATES_PATH)

    def get(self, name: str | None = None) -> ChatTemplate:
        """Return template by name (or ``default_template`` when ``None``)."""
        key = self.default_template if name is None else name.strip()
        if key not in self._templates:
            known = sorted(self._templates)
            raise ConfigSchemaError(f"Unknown chat_template '{key}'. Available: {known}")
        return self._templates[key]

    def register(self, template: ChatTemplate, overwrite: bool = False) -> None:
        """Register a custom ``ChatTemplate`` instance."""
        if not overwrite and template.name in self._templates:
            raise ConfigSchemaError(f"Chat template '{template.name}' is already registered.")
        self._templates[template.name] = template

    def names(self) -> list[str]:
        """Return sorted registered template names."""
        return sorted(self._templates)
