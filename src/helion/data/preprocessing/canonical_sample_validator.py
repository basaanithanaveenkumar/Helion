"""Canonical Helion SFT/RL turn schema, ChatML renderer, and integrity validator."""

import re
from typing import Any

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.registry import PROCESSORS

_ROLE_ALIASES: dict[str, str] = {
    "system": "system", "user": "user", "human": "user",
    "assistant": "assistant", "gpt": "assistant", "bot": "assistant", "model": "assistant",
    "tool": "tool", "function": "tool", "observation": "tool",
}
_CANONICAL_ROLES: frozenset[str] = frozenset({"system", "user", "assistant", "tool"})
_FORBIDDEN_CONTROL_TOKENS: tuple[str, ...] = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
_BALANCED_TAG_PAIRS: tuple[tuple[str, str], ...] = (
    ("<think>", "</think>"), ("<tool_call>", "</tool_call>"),
    ("<tool_response>", "</tool_response>"),
)
_TAG_TOKEN_RE = re.compile(r"</?(?:think|tool_call|tool_response)>")
IM_START, IM_END = "<|im_start|>", "<|im_end|>"
TOOL_OPEN, TOOL_CLOSE = "<tool_response>", "</tool_response>"


@PROCESSORS.register("canonical_sample_validator")
class CanonicalSampleValidator:
    """Single source of truth for Helion SFT/RL ChatML rendering and validation."""

    @staticmethod
    def normalize_role(raw_role: Any, strict: bool = False) -> str | None:
        """Map OpenAI/ShareGPT role aliases to ``system|user|assistant|tool``."""
        if isinstance(raw_role, str) and raw_role.strip():
            if (norm := _ROLE_ALIASES.get(raw_role.strip().lower())) is not None:
                return norm
        if strict:
            raise ConfigSchemaError(f"Unsupported chat role: {raw_role!r}.")
        return None

    @staticmethod
    def _merge_reasoning(content: str, reasoning: Any) -> str:
        """Prepend optional reasoning wrapped in ``<think>...</think>`` without doubling."""
        if not isinstance(reasoning, str) or not reasoning.strip() or "<think>" in content:
            return content
        stripped = reasoning.strip()
        wrapped = stripped if "<think>" in stripped else f"<think>\n{stripped}\n</think>"
        return f"{wrapped}\n{content}" if content else wrapped

    def normalize_messages(self, raw_items: Any, strict: bool = False) -> list[dict[str, str]]:
        """Normalize OpenAI/ShareGPT message dicts into canonical ``[{role, content}]``."""
        if not isinstance(raw_items, list):
            return []
        turns: list[dict[str, str]] = []
        for item in raw_items:
            if not isinstance(item, dict) or (role := self.normalize_role(item.get("role") or item.get("from"), strict=strict)) is None:  # noqa: E501
                continue
            raw_c = item.get("content") if item.get("content") is not None else item.get("value")
            body = self._merge_reasoning("" if raw_c is None else str(raw_c).strip(), item.get("reasoning_content") or item.get("thinking"))  # noqa: E501
            if body:
                turns.append({"role": role, "content": body})
        return turns

    @staticmethod
    def render_turn(role: str, content: str) -> str:
        """Render one canonical turn matching ``SftLossMask`` byte-for-byte."""
        body = content
        if role == "tool" and not (body.startswith(TOOL_OPEN) and body.endswith(TOOL_CLOSE)):
            body = f"{TOOL_OPEN}{body}{TOOL_CLOSE}"
        return f"{IM_START}{role}\n{body}{IM_END}\n"

    def render_messages(
        self, messages: list[dict[str, str]], add_generation_prompt: bool = False
    ) -> str:
        """Render canonical turns to Helion ChatML, optionally appending assistant header."""
        parts = [self.render_turn(str(m["role"]), str(m["content"])) for m in messages]
        if add_generation_prompt:
            parts.append(f"{IM_START}assistant\n")
        return "".join(parts)

    @staticmethod
    def validate_text_integrity(text: str) -> list[str]:
        """Reject raw control-token injection and unbalanced reasoning/tool XML tags."""
        errors = [
            f"forbidden control token {tok!r} inside turn text"
            for tok in _FORBIDDEN_CONTROL_TOKENS if tok in text
        ]
        tags = _TAG_TOKEN_RE.findall(text)
        for open_tag, close_tag in _BALANCED_TAG_PAIRS:
            depth = 0
            for tag in tags:
                depth += 1 if tag == open_tag else (-1 if tag == close_tag else 0)
                if depth < 0:
                    errors.append(f"unmatched closing tag {close_tag!r}")
                    break
            if depth > 0:
                errors.append(f"unclosed tag {open_tag!r}")
        return errors

    def _validate_turns(self, messages: list[dict[str, str]]) -> list[str]:
        errors: list[str] = []
        for idx, msg in enumerate(messages):
            role, content = msg.get("role", ""), msg.get("content", "")
            if role not in _CANONICAL_ROLES:
                errors.append(f"turn {idx}: invalid role {role!r}")
            if not isinstance(content, str) or not content.strip():
                errors.append(f"turn {idx}: empty content")
            else:
                errors.extend(f"turn {idx}: {e}" for e in self.validate_text_integrity(content))
        return errors

    def validate_sft(self, messages: list[dict[str, str]]) -> tuple[bool, list[str]]:
        """Validate SFT conversation has >=2 turns and a user turn before an assistant turn."""
        errors = self._validate_turns(messages)
        if len(messages) < 2:
            errors.append("sft sample requires at least 2 turns")
        first_user = next((i for i, m in enumerate(messages) if m.get("role") == "user"), -1)
        if first_user < 0:
            errors.append("sft sample missing user turn")
        elif not any(m.get("role") == "assistant" and i > first_user for i, m in enumerate(messages)):  # noqa: E501
            errors.append("sft sample missing assistant turn after user")
        return not errors, errors

    def _validate_prompt(self, prompt_messages: list[dict[str, str]]) -> list[str]:
        errors = self._validate_turns(prompt_messages)
        if not prompt_messages:
            return [*errors, "prompt requires at least 1 turn"]
        if not any(m.get("role") == "user" for m in prompt_messages):
            errors.append("prompt missing user turn")
        if prompt_messages[-1].get("role") == "assistant":
            errors.append("prompt must not end with an assistant turn")
        return errors

    def validate_rlvr(
        self, prompt_messages: list[dict[str, str]], verifier_target: str
    ) -> tuple[bool, list[str]]:
        """Validate RLVR prompt messages and non-empty verifier target."""
        errors = self._validate_prompt(prompt_messages)
        if not isinstance(verifier_target, str) or not verifier_target.strip():
            errors.append("verifier_target must be non-empty")
        return not errors, errors

    @staticmethod
    def _validate_response(name: str, text: Any, validate_fn: Any) -> list[str]:
        if not isinstance(text, str) or not text.strip():
            return [f"{name} response must be non-empty"]
        return [f"{name}: {e}" for e in validate_fn(text)]

    def validate_preference(
        self, prompt_messages: list[dict[str, str]], chosen: str, rejected: str
    ) -> tuple[bool, list[str]]:
        """Validate preference pair has clean prompt and distinct valid responses."""
        errors = self._validate_prompt(prompt_messages) + self._validate_response("chosen", chosen, self.validate_text_integrity) + self._validate_response("rejected", rejected, self.validate_text_integrity)  # noqa: E501
        if chosen and rejected and chosen.strip() == rejected.strip():
            errors.append("chosen and rejected responses must differ")
        return not errors, errors

    def validate_reward_or_safety(
        self, prompt_messages: list[dict[str, str]], response: str, label: Any
    ) -> tuple[bool, list[str]]:
        """Validate reward-model or safety record prompt, response, and label."""
        errors = self._validate_prompt(prompt_messages) + self._validate_response("response", response, self.validate_text_integrity)  # noqa: E501
        if label is None or (isinstance(label, str) and not label.strip()):
            errors.append("label must be non-empty")
        return not errors, errors

    @staticmethod
    def _is_msg_list(val: Any) -> bool:
        return isinstance(val, list) and bool(val) and all(isinstance(x, dict) for x in val)

    def extract_preference_pair(
        self, raw_prompt: Any, raw_chosen: Any, raw_rejected: Any
    ) -> tuple[list[dict[str, str]], str, str] | None:
        """Extract canonical ``(prompt_messages, chosen_text, rejected_text)`` from str or lists."""
        is_c, is_r = self._is_msg_list(raw_chosen), self._is_msg_list(raw_rejected)
        if is_c and is_r:
            c_m, r_m = self.normalize_messages(raw_chosen), self.normalize_messages(raw_rejected)
            if not c_m or not r_m or c_m[-1]["role"] != "assistant" or r_m[-1]["role"] != "assistant":  # noqa: E501
                return None
            p_m = self._resolve_prompt(raw_prompt, c_m[:-1], r_m[:-1])
            return (p_m, c_m[-1]["content"], r_m[-1]["content"]) if p_m else None
        if is_c or is_r:
            return None
        chosen = raw_chosen.strip() if isinstance(raw_chosen, str) else ""
        rejected = raw_rejected.strip() if isinstance(raw_rejected, str) else ""
        p_m = self._normalize_prompt(raw_prompt)
        return (p_m, chosen, rejected) if (p_m and chosen and rejected) else None

    def _normalize_prompt(self, raw_prompt: Any) -> list[dict[str, str]]:
        if isinstance(raw_prompt, list):
            return self.normalize_messages(raw_prompt)
        return [{"role": "user", "content": raw_prompt.strip()}] if isinstance(raw_prompt, str) and raw_prompt.strip() else []  # noqa: E501

    def _resolve_prompt(
        self, raw_prompt: Any, c_prefix: list[dict[str, str]], r_prefix: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        explicit = self._normalize_prompt(raw_prompt)
        if c_prefix and c_prefix == r_prefix and len(c_prefix) >= len(explicit):
            return c_prefix
        return explicit
