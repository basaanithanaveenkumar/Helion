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
                start_idx = len("<tool_response>")
                end_idx = -len("</tool_response>")
                inner = segment[start_idx:end_idx]
                open_tag_id = self.tokenizer.encode_special("<tool_response>")
                close_tag_id = self.tokenizer.encode_special("</tool_response>")
                inner_ids = self.tokenizer.encode(inner, allow_special=False)
                block_ids = [open_tag_id] + inner_ids + [close_tag_id]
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
            is_pre_wrapped = (
                content.startswith("<tool_response>") and content.endswith("</tool_response>")
            )
            if is_pre_wrapped:
                inner = content[len("<tool_response>") : -len("</tool_response>")]
            else:
                inner = content
            open_tag_id = self.tokenizer.encode_special("<tool_response>")
            close_tag_id = self.tokenizer.encode_special("</tool_response>")
            inner_ids = self.tokenizer.encode(inner, allow_special=False)
            body_ids = [open_tag_id] + inner_ids + [close_tag_id]
        else:
            body_ids = self.tokenizer.encode(content, allow_special=False)
        tail_ids = [im_end] + self.tokenizer.encode("\n", allow_special=False)
        turn_ids = header_ids + body_ids + tail_ids
        return turn_ids, [self.IGNORE_INDEX] * len(turn_ids)

    def _pad_or_truncate(
        self,
        input_ids: list[int],
        labels: list[int],
        max_length: int | None,
    ) -> dict[str, list[int]]:
        """Truncate or right-pad ``input_ids``/``labels`` to ``max_length``."""
        if max_length is not None:
            if len(input_ids) > max_length:
                input_ids, labels = input_ids[:max_length], labels[:max_length]
            elif len(input_ids) < max_length:
                pad_len = max_length - len(input_ids)
                input_ids.extend([self.tokenizer.special_tokens.pad_id] * pad_len)
                labels.extend([self.IGNORE_INDEX] * pad_len)
        return {"input_ids": input_ids, "labels": labels}

    def encode_conversation(
        self,
        messages: list[dict[str, Any]],
        max_length: int | None = None,
    ) -> dict[str, list[int]]:
        """Return ``{"input_ids": [...], "labels": [...]}`` with exact SFT loss masking."""
        # Step 1: locate the last user turn (or assistant turn) to strip prior <think> blocks.
        last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
        last_asst = max(
            (i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1
        )
        strip_before = last_user if last_user >= 0 else last_asst
        im_start = self.tokenizer.encode_special("<|im_start|>")
        im_end = self.tokenizer.encode_special("<|im_end|>")
        nl_ids = self.tokenizer.encode("\n", allow_special=False)
        input_ids: list[int] = []
        labels: list[int] = []
        # Step 2: encode each turn, masking non-assistant turns and assistant headers/newlines.
        for idx, msg in enumerate(messages):
            role = str(msg["role"])
            content = str(msg["content"])
            if role != "assistant":
                t_ids, t_lbls = self._encode_masked_turn(role, content)
                input_ids.extend(t_ids)
                labels.extend(t_lbls)
                continue
            if self.strip_prior_thinking and idx < strip_before:
                content = _THINK_BLOCK_RE.sub("", content)
            hdr_text_ids = self.tokenizer.encode("assistant\n", allow_special=False)
            hdr = [im_start] + hdr_text_ids
            body_ids, body_lbls = self._encode_assistant_body(content)
            turn_ids = hdr + body_ids + [im_end] + nl_ids
            ign = self.IGNORE_INDEX
            turn_labels = [ign] * len(hdr) + body_lbls + [im_end] + [ign] * len(nl_ids)
            input_ids.extend(turn_ids)
            labels.extend(turn_labels)
        return self._pad_or_truncate(input_ids, labels, max_length)
