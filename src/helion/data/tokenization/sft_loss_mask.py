"""SFT loss mask generator auditing wrapper tokens, reasoning tags, and tool responses."""

import re
from typing import Any

from helion.data.tokenization.helion_tokenizer import HelionTokenizer

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\n?", flags=re.DOTALL)
_ASSISTANT_TAG_RE = re.compile(
    r"(<tool_response>.*?</tool_response>|<think>|</think>|<tool_call>|</tool_call>)",
    flags=re.DOTALL,
)


class SftLossMask:
    """Builds token IDs and loss labels (-100 masked) for multi-turn chat, reasoning, and tools.

    Included in loss: assistant text, ``<think>``, ``</think>``, ``<tool_call>``,
    ``</tool_call>``, and the assistant's closing ``<|im_end|>``.
    Masked (-100): system/user turns, ``<|im_start|>assistant\\n`` header,
    ``<tool_response>...</tool_response>`` blocks (including tags), and ``<|pad|>``.
    """

    IGNORE_INDEX: int = -100

    def __init__(
        self,
        tokenizer: HelionTokenizer,
        strip_prior_thinking: bool = True,
    ) -> None:
        """Configure SFT tokenization and masking rules."""
        self.tokenizer = tokenizer
        self.strip_prior_thinking = strip_prior_thinking

    def _encode_assistant_body(self, content: str) -> tuple[list[int], list[int]]:
        """Encode assistant body, masking inline ``<tool_response>`` blocks and keeping tags."""
        ids: list[int] = []
        labels: list[int] = []
        pos = 0
        for match in _ASSISTANT_TAG_RE.finditer(content):
            if match.start() > pos:
                chunk_ids = self.tokenizer.encode(content[pos : match.start()], allow_special=False)
                ids.extend(chunk_ids)
                labels.extend(chunk_ids)
            segment = match.group(0)
            if segment.startswith("<tool_response>"):
                inner = segment[len("<tool_response>") : -len("</tool_response>")]
                block_ids = (
                    [self.tokenizer.encode_special("<tool_response>")]
                    + self.tokenizer.encode(inner, allow_special=False)
                    + [self.tokenizer.encode_special("</tool_response>")]
                )
                ids.extend(block_ids)
                labels.extend([self.IGNORE_INDEX] * len(block_ids))
            else:
                tag_id = self.tokenizer.encode_special(segment)
                ids.append(tag_id)
                labels.append(tag_id)
            pos = match.end()
        if pos < len(content):
            tail_ids = self.tokenizer.encode(content[pos:], allow_special=False)
            ids.extend(tail_ids)
            labels.extend(tail_ids)
        return ids, labels

    def _encode_masked_turn(self, role: str, content: str) -> tuple[list[int], list[int]]:
        """Encode a system, user, or tool turn completely masked with ``IGNORE_INDEX``."""
        im_start = self.tokenizer.encode_special("<|im_start|>")
        im_end = self.tokenizer.encode_special("<|im_end|>")
        header_ids = [im_start] + self.tokenizer.encode(f"{role}\n", allow_special=False)
        if role == "tool":
            body_ids = (
                [self.tokenizer.encode_special("<tool_response>")]
                + self.tokenizer.encode(content, allow_special=False)
                + [self.tokenizer.encode_special("</tool_response>")]
            )
        else:
            body_ids = self.tokenizer.encode(content, allow_special=False)
        tail_ids = [im_end] + self.tokenizer.encode("\n", allow_special=False)
        turn_ids = header_ids + body_ids + tail_ids
        return turn_ids, [self.IGNORE_INDEX] * len(turn_ids)

    def encode_conversation(
        self,
        messages: list[dict[str, Any]],
        max_length: int | None = None,
    ) -> dict[str, list[int]]:
        """Return ``{"input_ids": [...], "labels": [...]}`` with exact SFT loss masking."""
        # Preserve thoughts inside the active tool-call loop (after the last user message).
        last_user_idx = max(
            (idx for idx, msg in enumerate(messages) if msg.get("role") == "user"),
            default=-1,
        )
        strip_before_idx = (
            last_user_idx
            if last_user_idx >= 0
            else max(
                (idx for idx, msg in enumerate(messages) if msg.get("role") == "assistant"),
                default=-1,
            )
        )
        im_start = self.tokenizer.encode_special("<|im_start|>")
        im_end = self.tokenizer.encode_special("<|im_end|>")
        newline_ids = self.tokenizer.encode("\n", allow_special=False)
        input_ids: list[int] = []
        labels: list[int] = []

        for idx, msg in enumerate(messages):
            role = str(msg["role"])
            content = str(msg["content"])
            if role != "assistant":
                t_ids, t_labels = self._encode_masked_turn(role, content)
                input_ids.extend(t_ids)
                labels.extend(t_labels)
                continue
            if self.strip_prior_thinking and idx < strip_before_idx:
                content = _THINK_BLOCK_RE.sub("", content)
            header = [im_start] + self.tokenizer.encode("assistant\n", allow_special=False)
            body_ids, body_labels = self._encode_assistant_body(content)
            input_ids.extend(header + body_ids + [im_end] + newline_ids)
            labels.extend(
                [self.IGNORE_INDEX] * len(header)
                + body_labels
                + [im_end]
                + [self.IGNORE_INDEX] * len(newline_ids)
            )
        if max_length is not None:
            if len(input_ids) > max_length:
                input_ids = input_ids[:max_length]
                labels = labels[:max_length]
            elif len(input_ids) < max_length:
                pad_len = max_length - len(input_ids)
                input_ids.extend([self.tokenizer.special_tokens.pad_id] * pad_len)
                labels.extend([self.IGNORE_INDEX] * pad_len)
        return {"input_ids": input_ids, "labels": labels}
