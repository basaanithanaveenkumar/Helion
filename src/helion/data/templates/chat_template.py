"""LLaMA-Factory-inspired chat template unifying SFT, preference, and RL encoding."""

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.registry import PROCESSORS
from helion.data.templates.template_slot import TemplateSlot

if TYPE_CHECKING:
    from helion.data.tokenization.helion_tokenizer import HelionTokenizer

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\n?", flags=re.DOTALL)


@PROCESSORS.register("chat_template")
class ChatTemplate:
    """Single source of truth for conversation wire format, loss masking, and stop IDs."""

    IGNORE_INDEX: int = -100

    def __init__(
        self,
        name: str,
        format_system: TemplateSlot,
        format_user: TemplateSlot,
        format_assistant_header: TemplateSlot,
        format_assistant_tail: TemplateSlot,
        format_tool: TemplateSlot,
        stop_words: tuple[str, ...] = ("<|im_end|>", "<|endoftext|>"),
        thought_words: tuple[str, str] = ("<think>", "</think>"),
        tool_words: tuple[str, str] = ("<tool_call>", "</tool_call>"),
        tool_response_words: tuple[str, str] = ("<tool_response>", "</tool_response>"),
        special_tokens: frozenset[str] = frozenset(),
        enable_thinking: bool = True,
        no_think_prefix: str = "<think>\n</think>\n",
        strip_prior_thinking: bool = True,
        default_system: str | None = None,
    ) -> None:
        """Store validated slot definitions and reasoning/tool control tokens."""
        if not name or not name.strip():
            raise ConfigSchemaError("ChatTemplate name must be non-empty.")
        self.name = name.strip()
        self.format_system = format_system
        self.format_user = format_user
        self.format_assistant_header = format_assistant_header
        self.format_assistant_tail = format_assistant_tail
        self.format_tool = format_tool
        self.stop_words = tuple(stop_words)
        self._stop_set = frozenset(self.stop_words)
        self.thought_words = (thought_words[0], thought_words[1])
        self.tool_words = (tool_words[0], tool_words[1])
        self.tool_response_words = (tool_response_words[0], tool_response_words[1])
        self.special_tokens = special_tokens
        self.enable_thinking = bool(enable_thinking)
        self.no_think_prefix = str(no_think_prefix)
        self.strip_prior_thinking = bool(strip_prior_thinking)
        self.default_system = default_system
        resp_open, resp_close = re.escape(self.tool_response_words[0]), re.escape(
            self.tool_response_words[1]
        )
        t_open, t_close = re.escape(self.thought_words[0]), re.escape(self.thought_words[1])
        c_open, c_close = re.escape(self.tool_words[0]), re.escape(self.tool_words[1])
        self._assistant_tag_re = re.compile(
            rf"({resp_open}.*?{resp_close}|{t_open}|{t_close}|{c_open}|{c_close})",
            flags=re.DOTALL,
        )

    def _unwrap_tool(self, content: str) -> str:
        """Avoid double-wrapping tool text that already has response tags."""
        open_tag, close_tag = self.tool_response_words
        if content.startswith(open_tag) and content.endswith(close_tag):
            return content[len(open_tag) : -len(close_tag)]
        return content

    def _with_default_system(self, messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Prepend ``default_system`` only when no system turn is present."""
        items = list(messages)
        if not items or not self.default_system:
            return items
        if any(str(m.get("role", "")) == "system" for m in items):
            return items
        return [{"role": "system", "content": self.default_system}, *items]

    def _resolve_thinking(self, enable_thinking: bool | None) -> bool:
        return self.enable_thinking if enable_thinking is None else bool(enable_thinking)

    def _render_single_turn(self, role: str, content: str) -> str:
        """Render one canonical turn to text using the matching role slot."""
        if role == "system":
            return self.format_system.render(content)
        if role == "user":
            return self.format_user.render(content)
        if role == "tool":
            return self.format_tool.render(self._unwrap_tool(content))
        if role == "assistant":
            return (
                self.format_assistant_header.render()
                + content
                + self.format_assistant_tail.render()
            )
        raise ConfigSchemaError(f"Unsupported chat role {role!r} for template '{self.name}'.")

    def render_messages(
        self,
        messages: Sequence[dict[str, Any]],
        add_generation_prompt: bool = False,
        enable_thinking: bool | None = None,
    ) -> str:
        """Render canonical messages to text, optionally adding assistant generation header."""
        turns = self._with_default_system(messages)
        parts = [self._render_single_turn(str(m["role"]), str(m["content"])) for m in turns]
        if add_generation_prompt:
            parts.append(self.format_assistant_header.render())
            if not self._resolve_thinking(enable_thinking) and self.no_think_prefix:
                parts.append(self.no_think_prefix)
        return "".join(parts)

    def _encode_special_or_text(
        self, tokenizer: "HelionTokenizer", tag: str, known: frozenset[str]
    ) -> list[int]:
        if tag in self.special_tokens and tag in known:
            return [tokenizer.encode_special(tag)]
        return tokenizer.encode(tag, allow_special=False)

    def _encode_assistant_body(
        self, tokenizer: "HelionTokenizer", content: str, known: frozenset[str]
    ) -> tuple[list[int], list[int]]:
        """Encode assistant body, keeping thought/tool tags and masking inline tool responses."""
        ids: list[int] = []
        labels: list[int] = []
        resp_open, resp_close = self.tool_response_words
        pos = 0
        for match in self._assistant_tag_re.finditer(content):
            if match.start() > pos:
                chunk = tokenizer.encode(content[pos : match.start()], allow_special=False)
                ids.extend(chunk)
                labels.extend(chunk)
            seg = match.group(0)
            if seg.startswith(resp_open):
                inner = seg[len(resp_open) : -len(resp_close)]
                block = (
                    self._encode_special_or_text(tokenizer, resp_open, known)
                    + tokenizer.encode(inner, allow_special=False)
                    + self._encode_special_or_text(tokenizer, resp_close, known)
                )
                ids.extend(block)
                labels.extend([self.IGNORE_INDEX] * len(block))
            else:
                tag_ids = self._encode_special_or_text(tokenizer, seg, known)
                ids.extend(tag_ids)
                labels.extend(tag_ids)
            pos = match.end()
        if pos < len(content):
            tail = tokenizer.encode(content[pos:], allow_special=False)
            ids.extend(tail)
            labels.extend(tail)
        return ids, labels

    def encode_prompt(
        self,
        tokenizer: "HelionTokenizer",
        messages: Sequence[dict[str, Any]],
        enable_thinking: bool | None = None,
    ) -> list[int]:
        """Encode prompt turns plus generation header with prompt-injection safety."""
        turns = self._with_default_system(messages)
        known = frozenset(tokenizer.special_tokens.all_tokens)
        prompt_ids: list[int] = []
        for msg in turns:
            role, content = str(msg["role"]), str(msg["content"])
            if role == "system":
                prompt_ids.extend(self.format_system.encode(tokenizer, content, known))
            elif role == "user":
                prompt_ids.extend(self.format_user.encode(tokenizer, content, known))
            elif role == "tool":
                prompt_ids.extend(
                    self.format_tool.encode(tokenizer, self._unwrap_tool(content), known)
                )
            elif role == "assistant":
                prompt_ids.extend(self.format_assistant_header.encode(tokenizer, "", known))
                body_ids, _ = self._encode_assistant_body(tokenizer, content, known)
                prompt_ids.extend(body_ids)
                prompt_ids.extend(self.format_assistant_tail.encode(tokenizer, "", known))
            else:
                raise ConfigSchemaError(f"Unsupported chat role {role!r}.")
        prompt_ids.extend(self.format_assistant_header.encode(tokenizer, "", known))
        if not self._resolve_thinking(enable_thinking) and self.no_think_prefix:
            prefix_ids, _ = self._encode_assistant_body(tokenizer, self.no_think_prefix, known)
            prompt_ids.extend(prefix_ids)
        return prompt_ids

    def encode_oneturn(
        self,
        tokenizer: "HelionTokenizer",
        messages: Sequence[dict[str, Any]],
        enable_thinking: bool | None = None,
    ) -> tuple[list[int], list[int]]:
        """Return ``(prompt_ids, response_ids)`` for single-turn SFT, DPO, or RLVR."""
        turns = self._with_default_system(messages)
        if not turns or str(turns[-1]["role"]) != "assistant":
            raise ConfigSchemaError("encode_oneturn requires the final turn to be 'assistant'.")
        known = frozenset(tokenizer.special_tokens.all_tokens)
        prompt_ids = self.encode_prompt(tokenizer, turns[:-1], enable_thinking=enable_thinking)
        body_ids, _ = self._encode_assistant_body(tokenizer, str(turns[-1]["content"]), known)
        tail_ids = self.format_assistant_tail.encode(tokenizer, "", known)
        return prompt_ids, body_ids + tail_ids

    def encode_multiturn(
        self,
        tokenizer: "HelionTokenizer",
        messages: Sequence[dict[str, Any]],
        max_length: int | None = None,
        train_on_prompt: bool = False,
        mask_history: bool = False,
        strip_prior_thinking: bool | None = None,
    ) -> dict[str, list[int]]:
        """Return ``{"input_ids": [...], "labels": [...]}`` with exact loss masking."""
        turns = self._with_default_system(messages)
        known = frozenset(tokenizer.special_tokens.all_tokens)
        do_strip = (
            self.strip_prior_thinking
            if strip_prior_thinking is None
            else strip_prior_thinking
        )
        last_user = max((i for i, m in enumerate(turns) if m.get("role") == "user"), default=-1)
        last_asst = max(
            (i for i, m in enumerate(turns) if m.get("role") == "assistant"), default=-1
        )
        strip_before = last_user if last_user >= 0 else last_asst
        input_ids: list[int] = []
        labels: list[int] = []
        for idx, msg in enumerate(turns):
            role, content = str(msg["role"]), str(msg["content"])
            if role != "assistant":
                slot = (
                    self.format_system
                    if role == "system"
                    else self.format_user
                    if role == "user"
                    else self.format_tool
                )
                body = self._unwrap_tool(content) if role == "tool" else content
                t_ids = slot.encode(tokenizer, body, known)
                keep_loss = train_on_prompt and not mask_history and role != "tool"
                input_ids.extend(t_ids)
                labels.extend(t_ids if keep_loss else [self.IGNORE_INDEX] * len(t_ids))
                continue
            if do_strip and idx < strip_before:
                content = _THINK_BLOCK_RE.sub("", content)
            hdr = self.format_assistant_header.encode(tokenizer, "", known)
            body_ids, body_lbls = self._encode_assistant_body(tokenizer, content, known)
            tail_ids, tail_lbls = self.format_assistant_tail.encode_with_stop_mask(
                tokenizer, self._stop_set, self.IGNORE_INDEX
            )
            turn_ids = hdr + body_ids + tail_ids
            if mask_history and idx != last_asst:
                turn_lbls = [self.IGNORE_INDEX] * len(turn_ids)
            else:
                hdr_lbls = hdr if train_on_prompt else [self.IGNORE_INDEX] * len(hdr)
                turn_lbls = hdr_lbls + body_lbls + tail_lbls
            input_ids.extend(turn_ids)
            labels.extend(turn_lbls)
        return self._pad_or_truncate(tokenizer, input_ids, labels, max_length)

    def _pad_or_truncate(
        self,
        tokenizer: "HelionTokenizer",
        input_ids: list[int],
        labels: list[int],
        max_length: int | None,
    ) -> dict[str, list[int]]:
        if max_length is not None:
            if len(input_ids) > max_length:
                input_ids, labels = input_ids[:max_length], labels[:max_length]
            elif len(input_ids) < max_length:
                pad_len = max_length - len(input_ids)
                input_ids.extend([tokenizer.special_tokens.pad_id] * pad_len)
                labels.extend([self.IGNORE_INDEX] * pad_len)
        return {"input_ids": input_ids, "labels": labels}

    def stop_token_ids(self, tokenizer: "HelionTokenizer") -> tuple[int, ...]:
        """Resolve declared ``stop_words`` into deduplicated exact token IDs."""
        known = frozenset(tokenizer.special_tokens.all_tokens)
        stop_ids: list[int] = []
        for word in self.stop_words:
            if word in known:
                tid = tokenizer.encode_special(word)
            else:
                encoded = tokenizer.encode(word, allow_special=False)
                if len(encoded) != 1:
                    continue
                tid = encoded[0]
            if tid not in stop_ids:
                stop_ids.append(tid)
        return tuple(stop_ids)
