"""Chat and reasoning message formatter preserving ``<think>...</think>`` blocks."""

from typing import Any

from helion.core.registry import PROCESSORS

_ROLE_ALIASES = {
    "human": "user",
    "gpt": "assistant",
    "bot": "assistant",
    "model": "assistant",
    "system": "system",
    "user": "user",
    "assistant": "assistant",
    "tool": "tool",
    "function": "tool",
}
_PROMPT_KEYS = ("prompt", "instruction", "question", "problem", "input")
_RESPONSE_KEYS = ("response", "completion", "output", "answer", "solution")
_REASONING_KEYS = ("reasoning", "thinking", "thought", "reasoning_content")


@PROCESSORS.register("chat_message_formatter")
class ChatMessageFormatter:
    """Normalizes chat/instruction schemas to ``<|im_start|>role\\ncontent<|im_end|>``."""

    def __init__(
        self,
        start_token: str = "<|im_start|>",
        end_token: str = "<|im_end|>",
        default_format: str = "auto",
    ) -> None:
        """Configure turn sentinel tokens and default schema detection mode."""
        self.start_token = start_token
        self.end_token = end_token
        self.default_format = default_format

    def format_turn(self, role: str, content: str) -> str:
        """Render one role/content turn with sentinel delimiters."""
        norm_role = _ROLE_ALIASES.get(role.strip().lower(), role.strip().lower() or "user")
        return f"{self.start_token}{norm_role}\n{content.strip()}{self.end_token}"

    def _format_messages(self, items: list[Any]) -> str:
        """Format OpenAI-style ``messages`` or ShareGPT-style ``conversations`` lists."""
        turns: list[str] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or item.get("from") or "user")
            content = item.get("content")
            if content is None:
                content = item.get("value")
            reasoning = item.get("reasoning_content") or item.get("thinking")
            body = "" if content is None else str(content).strip()
            if isinstance(reasoning, str) and reasoning.strip():
                stripped = reasoning.strip()
                wrapped = stripped if "<think>" in stripped else f"<think>\n{stripped}\n</think>"
                body = f"{wrapped}\n{body}" if body else wrapped
            if body:
                turns.append(self.format_turn(role, body))
        return "\n".join(turns)

    def _format_prompt_response(self, record: dict[str, Any]) -> str:
        """Format prompt/instruction + optional reasoning + response records."""
        prompt = self._first_non_empty(record, _PROMPT_KEYS)
        response = self._first_non_empty(record, _RESPONSE_KEYS)
        reasoning = self._first_non_empty(record, _REASONING_KEYS)
        if not prompt and not response and not reasoning:
            return ""
        turns: list[str] = []
        if prompt:
            turns.append(self.format_turn("user", prompt))
        assistant_parts: list[str] = []
        if reasoning:
            wrapped = reasoning if "<think>" in reasoning else f"<think>\n{reasoning}\n</think>"
            assistant_parts.append(wrapped)
        if response:
            assistant_parts.append(response)
        if assistant_parts:
            turns.append(self.format_turn("assistant", "\n".join(assistant_parts)))
        return "\n".join(turns)

    @staticmethod
    def _first_non_empty(record: dict[str, Any], keys: tuple[str, ...]) -> str:
        """Return the first non-empty string value found across candidate ``keys``."""
        for key in keys:
            val = record.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return ""

    def format_record(
        self,
        record: dict[str, Any],
        message_format: str | None = None,
        text_field: str | list[str] = "text",
    ) -> str:
        """Format ``record`` according to ``message_format`` while preserving ``<think>`` blocks."""
        fmt = (message_format or self.default_format).lower()
        if fmt == "messages" or (fmt == "auto" and isinstance(record.get("messages"), list)):
            raw = record.get("messages")
            return self._format_messages(raw) if isinstance(raw, list) else ""
        if fmt == "conversations" or (
            fmt == "auto" and isinstance(record.get("conversations"), list)
        ):
            raw = record.get("conversations")
            return self._format_messages(raw) if isinstance(raw, list) else ""
        if fmt == "prompt_response":
            return self._format_prompt_response(record)
        if fmt == "auto":
            if isinstance(text_field, str) and isinstance(record.get(text_field), list):
                return self._format_messages(record[text_field])
            formatted = self._format_prompt_response(record)
            if formatted:
                return formatted
        if isinstance(text_field, list):
            return "\n\n".join(str(record[k]) for k in text_field if record.get(k))
        val = record.get(text_field)
        return val if isinstance(val, str) else ""
