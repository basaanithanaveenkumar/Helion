"""Chat and reasoning message formatter backed by ``CanonicalSampleValidator``."""

from typing import Any

from helion.core.registry import PROCESSORS
from helion.data.preprocessing.canonical_sample_validator import (
    IM_END,
    IM_START,
    CanonicalSampleValidator,
)
from helion.data.preprocessing.prompt_template_registry import PromptTemplateRegistry
from helion.data.templates.chat_template import ChatTemplate
from helion.data.templates.chat_template_registry import ChatTemplateRegistry

_PROMPT_KEYS = ("prompt", "instruction", "question", "problem", "input", "adversarial", "vanilla")
_RESPONSE_KEYS = ("response", "completion", "output", "answer", "solution")
_REASONING_KEYS = ("reasoning", "thinking", "thought", "reasoning_content")


@PROCESSORS.register("chat_message_formatter")
class ChatMessageFormatter:
    """Normalizes and validates chat/instruction schemas via ``ChatTemplate``."""

    def __init__(
        self,
        start_token: str = IM_START,
        end_token: str = IM_END,
        default_format: str = "auto",
        validate: bool = True,
        validator: CanonicalSampleValidator | None = None,
        prompt_template: str | None = None,
        domain: str = "english",
        has_thinking: bool = False,
        template_registry: PromptTemplateRegistry | None = None,
        chat_template: str | ChatTemplate = "helion_chatml",
        enable_thinking: bool | None = None,
    ) -> None:
        """Configure turn delimiters, schema mode, validation, and chat/system templates."""
        self.start_token = start_token
        self.end_token = end_token
        self.default_format = default_format
        self.validate = validate
        self.validator = validator if validator is not None else CanonicalSampleValidator()
        self.prompt_template = prompt_template
        self.domain = domain
        self.has_thinking = has_thinking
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

    def format_turn(self, role: str, content: str) -> str:
        """Render one canonical role/content turn with sentinel delimiters."""
        norm_role = self.validator.normalize_role(role) or "user"
        rendered = self.template.render_messages(
            [{"role": norm_role, "content": content.strip()}],
            add_generation_prompt=False,
            enable_thinking=self.enable_thinking,
        )
        if self.start_token != IM_START or self.end_token != IM_END:
            rendered = rendered.replace(IM_START, self.start_token).replace(IM_END, self.end_token)
        return rendered

    @staticmethod
    def _first_non_empty(record: dict[str, Any], keys: tuple[str, ...]) -> str:
        """Return the first non-empty string value found across candidate ``keys``."""
        for key in keys:
            val = record.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return ""

    def _extract_prompt_response(self, record: dict[str, Any]) -> list[dict[str, str]]:
        """Extract canonical user/assistant turns from prompt/response fields."""
        prompt = self._first_non_empty(record, _PROMPT_KEYS)
        response = self._first_non_empty(record, _RESPONSE_KEYS)
        reasoning = self._first_non_empty(record, _REASONING_KEYS)
        if not prompt and not response and not reasoning:
            return []
        turns: list[dict[str, str]] = []
        if prompt:
            turns.append({"role": "user", "content": prompt})
        assistant_parts: list[str] = []
        if reasoning:
            wrapped = reasoning if "<think>" in reasoning else f"<think>\n{reasoning}\n</think>"
            assistant_parts.append(wrapped)
        if response:
            assistant_parts.append(response)
        if assistant_parts:
            turns.append({"role": "assistant", "content": "\n".join(assistant_parts)})
        return turns

    def _maybe_prepend_system(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        """Prepend default system prompt when configured and missing from ``messages``."""
        if not messages or self.prompt_template is None or self.template_registry is None:
            return messages
        return self.template_registry.ensure_system_prompt(
            messages,
            self.prompt_template,
            domain=self.domain,
            has_thinking=self.has_thinking,
        )

    def extract_messages(
        self,
        record: dict[str, Any],
        message_format: str | None = None,
        text_field: str | list[str] = "text",
    ) -> list[dict[str, str]]:
        """Extract canonical ``[{role, content}]`` turns shared with ``SftLossMask``."""
        fmt = (message_format or self.default_format).lower()
        if fmt == "messages" or (fmt == "auto" and isinstance(record.get("messages"), list)):
            turns = self.validator.normalize_messages(record.get("messages"))
            return self._maybe_prepend_system(turns)
        if fmt == "conversations" or (
            fmt == "auto" and isinstance(record.get("conversations"), list)
        ):
            turns = self.validator.normalize_messages(record.get("conversations"))
            return self._maybe_prepend_system(turns)
        if fmt == "prompt_response":
            turns = self._extract_prompt_response(record)
            return self._maybe_prepend_system(turns)
        if fmt == "auto":
            if isinstance(text_field, str) and isinstance(record.get(text_field), list):
                turns = self.validator.normalize_messages(record[text_field])
                return self._maybe_prepend_system(turns)
            turns = self._extract_prompt_response(record)
            return self._maybe_prepend_system(turns)
        return []

    def format_record(
        self,
        record: dict[str, Any],
        message_format: str | None = None,
        text_field: str | list[str] = "text",
    ) -> str:
        """Render validated Helion ChatML matching ``SftLossMask`` byte-for-byte."""
        messages = self.extract_messages(record, message_format=message_format, text_field=text_field)  # noqa: E501
        if messages:
            if self.validate:
                ok, _ = self.validator.validate_sft(messages)
                if not ok:
                    return ""
            rendered = self.template.render_messages(
                messages,
                add_generation_prompt=False,
                enable_thinking=self.enable_thinking,
            )
            if self.start_token != IM_START or self.end_token != IM_END:
                rendered = rendered.replace(IM_START, self.start_token).replace(
                    IM_END, self.end_token
                )
            return rendered
        fmt = (message_format or self.default_format).lower()
        if fmt in {"messages", "conversations", "prompt_response"}:
            return ""
        if isinstance(text_field, list):
            return "\n\n".join(str(record[k]) for k in text_field if record.get(k))
        val = record.get(text_field)
        return val if isinstance(val, str) else ""
