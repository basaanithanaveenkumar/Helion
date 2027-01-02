"""SFT loss mask generator delegating wire format and masking to ``ChatTemplate``."""

from typing import Any

from helion.data.templates.chat_template import ChatTemplate
from helion.data.templates.chat_template_registry import ChatTemplateRegistry
from helion.data.tokenization.helion_tokenizer import HelionTokenizer


class SftLossMask:
    """Builds token IDs and loss labels (-100 masked) for multi-turn chat, reasoning, and tools.

    Delegates token encoding and loss masking to the configured ``ChatTemplate`` so SFT,
    preference, and RL share one exact wire format.
    """

    IGNORE_INDEX: int = -100

    def __init__(
        self,
        tokenizer: HelionTokenizer,
        strip_prior_thinking: bool = True,
        chat_template: str | ChatTemplate = "helion_chatml",
        train_on_prompt: bool = False,
        mask_history: bool = False,
    ) -> None:
        """Configure SFT tokenization, template, and masking rules."""
        self.tokenizer = tokenizer
        self.strip_prior_thinking = strip_prior_thinking
        self.train_on_prompt = train_on_prompt
        self.mask_history = mask_history
        self.template: ChatTemplate = (
            chat_template
            if isinstance(chat_template, ChatTemplate)
            else ChatTemplateRegistry.get_default().get(chat_template)
        )

    def encode_conversation(
        self,
        messages: list[dict[str, Any]],
        max_length: int | None = None,
    ) -> dict[str, list[int]]:
        """Return ``{"input_ids": [...], "labels": [...]}`` with exact SFT loss masking."""
        return self.template.encode_multiturn(
            tokenizer=self.tokenizer,
            messages=messages,
            max_length=max_length,
            train_on_prompt=self.train_on_prompt,
            mask_history=self.mask_history,
            strip_prior_thinking=self.strip_prior_thinking,
        )
