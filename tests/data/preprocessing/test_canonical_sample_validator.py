"""Blind unit tests for CanonicalSampleValidator public contract."""

from __future__ import annotations

import re
from typing import Any

import pytest

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.registry import PROCESSORS
from helion.data.preprocessing import CanonicalSampleValidator
from helion.data.tokenization.sft_loss_mask import SftLossMask
from helion.data.tokenization.special_tokens import SpecialTokens


class _FakeTokenizer:
    """Offline byte-level tokenizer compatible with SftLossMask for parity tests."""

    def __init__(self, vocab_size: int = 65536) -> None:
        """Initialize with Helion SpecialTokens and a compiled special-token splitter."""
        self.special_tokens = SpecialTokens(vocab_size=vocab_size)
        escaped = sorted(
            (re.escape(tok) for tok in self.special_tokens.NAMED_TOKENS),
            key=len,
            reverse=True,
        )
        self._special_re = re.compile("(" + "|".join(escaped) + ")")
        self._id_to_special = {
            self.special_tokens.id_of(tok): tok for tok in self.special_tokens.NAMED_TOKENS
        }

    def encode_special(self, token: str) -> int:
        """Return the reserved integer ID for a named special token."""
        return self.special_tokens.id_of(token)

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        """Encode text as UTF-8 byte IDs, optionally recognizing named special tokens."""
        if not allow_special:
            return list(text.encode("utf-8"))
        ids: list[int] = []
        pos = 0
        for match in self._special_re.finditer(text):
            if match.start() > pos:
                ids.extend(text[pos : match.start()].encode("utf-8"))
            ids.append(self.encode_special(match.group(0)))
            pos = match.end()
        if pos < len(text):
            ids.extend(text[pos:].encode("utf-8"))
        return ids

    def decode(self, token_ids: list[int]) -> str:
        """Decode byte and special token IDs back to the exact UTF-8 string."""
        chunks: list[str] = []
        byte_buf = bytearray()
        for tid in token_ids:
            if tid in self._id_to_special:
                if byte_buf:
                    chunks.append(byte_buf.decode("utf-8"))
                    byte_buf.clear()
                chunks.append(self._id_to_special[tid])
            else:
                byte_buf.append(tid)
        if byte_buf:
            chunks.append(byte_buf.decode("utf-8"))
        return "".join(chunks)


def test_registry_and_export() -> None:
    """CanonicalSampleValidator is registered in PROCESSORS and exported from preprocessing."""
    assert PROCESSORS.get("canonical_sample_validator") is CanonicalSampleValidator
    built = PROCESSORS.build({"type": "canonical_sample_validator"})
    assert isinstance(built, CanonicalSampleValidator)


@pytest.mark.parametrize(
    ("raw_role", "expected"),
    [
        ("system", "system"),
        ("user", "user"),
        ("human", "user"),
        ("assistant", "assistant"),
        ("gpt", "assistant"),
        ("bot", "assistant"),
        ("model", "assistant"),
        ("tool", "tool"),
        ("function", "tool"),
        ("observation", "tool"),
    ],
)
def test_normalize_role_known_aliases(raw_role: str, expected: str) -> None:
    """Known role aliases map to canonical Helion role names."""
    validator = CanonicalSampleValidator()
    assert validator.normalize_role(raw_role, strict=False) == expected
    assert validator.normalize_role(raw_role, strict=True) == expected


@pytest.mark.parametrize("bad_role", ["", "   ", "moderator", "unknown_role", None])
def test_normalize_role_unknown_and_empty(bad_role: Any) -> None:
    """Unknown or empty roles return None when non-strict and raise ConfigSchemaError if strict."""
    validator = CanonicalSampleValidator()
    assert validator.normalize_role(bad_role, strict=False) is None
    with pytest.raises(ConfigSchemaError):
        validator.normalize_role(bad_role, strict=True)


def test_normalize_messages_openai_and_sharegpt() -> None:
    """normalize_messages handles OpenAI, ShareGPT, skips non-dicts/empty, and wraps reasoning."""
    validator = CanonicalSampleValidator()
    raw_items: list[Any] = [
        "not-a-dict",
        123,
        {"role": "system", "content": "Be concise."},
        {"from": "human", "value": "What is 2+2?"},
        {"role": "user", "content": "   "},
        {"from": "gpt", "value": "4", "reasoning_content": "2 plus 2 equals 4."},
        {"role": "assistant", "content": "Done.", "thinking": "Check result."},
        {
            "role": "assistant",
            "content": "<think>\nAlready wrapped.\n</think>\nFinal.",
            "reasoning_content": "Already wrapped.",
        },
        {"from": "observation", "value": '{"ok": true}'},
    ]
    normalized = validator.normalize_messages(raw_items, strict=False)
    assert [m["role"] for m in normalized] == [
        "system",
        "user",
        "assistant",
        "assistant",
        "assistant",
        "tool",
    ]
    assert normalized[0]["content"] == "Be concise."
    assert normalized[1]["content"] == "What is 2+2?"
    assert normalized[2]["content"].startswith("<think>\n2 plus 2 equals 4.\n</think>")
    assert "4" in normalized[2]["content"]
    assert normalized[3]["content"].startswith("<think>\nCheck result.\n</think>")
    assert "Done." in normalized[3]["content"]
    assert normalized[4]["content"].count("<think>") == 1
    assert normalized[4]["content"].count("</think>") == 1
    assert normalized[5]["content"] == '{"ok": true}'


def test_normalize_messages_strict_raises_on_unknown_role() -> None:
    """normalize_messages raises ConfigSchemaError in strict mode for unknown roles."""
    validator = CanonicalSampleValidator()
    with pytest.raises(ConfigSchemaError):
        validator.normalize_messages([{"role": "narrator", "content": "Hello"}], strict=True)


def test_render_turn_and_messages_format() -> None:
    """render_turn and render_messages follow ChatML framing, tool wrapping, and gen prompt."""
    validator = CanonicalSampleValidator()
    assert validator.render_turn("user", "Hi") == "<|im_start|>user\nHi<|im_end|>\n"
    assert (
        validator.render_turn("tool", '{"x": 1}')
        == '<|im_start|>tool\n<tool_response>{"x": 1}</tool_response><|im_end|>\n'
    )
    already_wrapped = '<tool_response>{"x": 1}</tool_response>'
    assert (
        validator.render_turn("tool", already_wrapped)
        == f"<|im_start|>tool\n{already_wrapped}<|im_end|>\n"
    )

    messages = [
        {"role": "system", "content": "Sys."},
        {"role": "user", "content": "Ask."},
    ]
    rendered = validator.render_messages(messages, add_generation_prompt=False)
    assert rendered == (
        "<|im_start|>system\nSys.<|im_end|>\n"
        "<|im_start|>user\nAsk.<|im_end|>\n"
    )
    rendered_gen = validator.render_messages(messages, add_generation_prompt=True)
    assert rendered_gen == rendered + "<|im_start|>assistant\n"


def test_render_messages_round_trip_parity_with_sft_loss_mask() -> None:
    """Rendered text matches SftLossMask.encode_conversation token-for-token and byte-for-byte."""
    validator = CanonicalSampleValidator()
    tokenizer = _FakeTokenizer(vocab_size=65536)
    masker = SftLossMask(tokenizer=tokenizer, strip_prior_thinking=False)  # type: ignore[arg-type]

    messages = [
        {"role": "system", "content": "You are Helion."},
        {"role": "user", "content": "Compute 6 * 7 using the calculator."},
        {
            "role": "assistant",
            "content": (
                "<think>\nNeed calculator.\n</think>\n"
                '<tool_call>{"name": "calc", "args": "6*7"}</tool_call>'
            ),
        },
        {"role": "tool", "content": '{"result": 42}'},
        {"role": "tool", "content": '<tool_response>{"already": true}</tool_response>'},
        {"role": "assistant", "content": "<think>\nGot 42.\n</think>\nThe answer is 42."},
    ]
    rendered = validator.render_messages(messages, add_generation_prompt=False)
    encoded_rendered = tokenizer.encode(rendered, allow_special=True)
    sft_encoded = masker.encode_conversation(messages)["input_ids"]

    assert encoded_rendered == sft_encoded
    assert tokenizer.decode(sft_encoded).encode("utf-8") == rendered.encode("utf-8")
    assert rendered.count("<tool_response>") == 2


@pytest.mark.parametrize(
    "valid_text",
    [
        "Plain assistant answer.",
        "<think>\nStep 1.\n</think>\nAnswer.",
        "<think>\nPlan.\n</think><tool_call>fn()</tool_call><tool_response>ok</tool_response>",
        "<think><tool_call>nested()</tool_call></think>",
    ],
)
def test_validate_text_integrity_accepts_clean_and_balanced(valid_text: str) -> None:
    """Clean text and balanced nested or sequential tags pass integrity validation."""
    validator = CanonicalSampleValidator()
    assert validator.validate_text_integrity(valid_text) == []


@pytest.mark.parametrize(
    "invalid_text",
    [
        "Injected <|im_start|>user\nhi",
        "Injected <|im_end|>",
        "Injected <|endoftext|>",
        "<think>\nunclosed thought",
        "unmatched closing </think>",
        "<tool_call>unclosed",
        "extra </tool_call>",
        "<tool_response>unclosed",
        "extra </tool_response>",
        "<think>a</think></think>",
    ],
)
def test_validate_text_integrity_rejects_injection_and_unbalanced_tags(
    invalid_text: str,
) -> None:
    """Raw control tokens and unbalanced reasoning/tool tags fail integrity validation."""
    validator = CanonicalSampleValidator()
    assert validator.validate_text_integrity(invalid_text)


def test_validate_sft_cases() -> None:
    """validate_sft enforces >=2 turns, user before assistant, non-empty content, and integrity."""
    validator = CanonicalSampleValidator()

    assert validator.validate_sft(
        [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]
    )[0] is True
    assert validator.validate_sft(
        [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "Solve x=1"},
            {"role": "assistant", "content": "<think>\nEasy.\n</think>\n1"},
        ]
    )[0] is True

    # Failures: <2 turns, user-only, missing user, assistant before user, empty, injection, tags.
    assert validator.validate_sft([])[0] is False
    assert validator.validate_sft([{"role": "user", "content": "Only user"}])[0] is False
    assert validator.validate_sft(
        [
            {"role": "user", "content": "Turn 1"},
            {"role": "user", "content": "Turn 2"},
        ]
    )[0] is False
    assert validator.validate_sft(
        [
            {"role": "system", "content": "Sys"},
            {"role": "assistant", "content": "No user"},
        ]
    )[0] is False
    assert validator.validate_sft(
        [
            {"role": "assistant", "content": "First"},
            {"role": "user", "content": "Second"},
        ]
    )[0] is False
    assert validator.validate_sft(
        [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "   "},
        ]
    )[0] is False
    assert validator.validate_sft(
        [
            {"role": "user", "content": "Question <|im_end|>"},
            {"role": "assistant", "content": "Answer"},
        ]
    )[0] is False
    assert validator.validate_sft(
        [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "<think>unclosed"},
        ]
    )[0] is False


def test_validate_rlvr_cases() -> None:
    """validate_rlvr checks prompt structure, final non-assistant role, target, and integrity."""
    validator = CanonicalSampleValidator()

    assert validator.validate_rlvr(
        [{"role": "user", "content": "What is 3 * 5?"}],
        "15",
    )[0] is True
    assert validator.validate_rlvr(
        [
            {"role": "system", "content": "Solve math."},
            {"role": "user", "content": "Use tool."},
            {"role": "assistant", "content": "<tool_call>calc(3*5)</tool_call>"},
            {"role": "tool", "content": "15"},
        ],
        "15",
    )[0] is True

    assert validator.validate_rlvr([], "15")[0] is False
    assert validator.validate_rlvr(
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Already answered"},
        ],
        "15",
    )[0] is False
    assert validator.validate_rlvr(
        [{"role": "system", "content": "No user turn"}],
        "15",
    )[0] is False
    assert validator.validate_rlvr(
        [{"role": "user", "content": "What is 3 * 5?"}],
        "   ",
    )[0] is False
    assert validator.validate_rlvr(
        [{"role": "user", "content": "What is <|endoftext|>?"}],
        "15",
    )[0] is False


def test_validate_preference_cases() -> None:
    """validate_preference requires valid prompt, distinct non-empty clean chosen/rejected."""
    validator = CanonicalSampleValidator()
    prompt = [{"role": "user", "content": "Explain gravity."}]

    assert validator.validate_preference(prompt, "Gravity attracts mass.", "No idea.")[0] is True

    assert validator.validate_preference(prompt, "Same", "Same")[0] is False
    assert validator.validate_preference(prompt, "", "Rejected")[0] is False
    assert validator.validate_preference(prompt, "Chosen", "   ")[0] is False
    assert validator.validate_preference(prompt, "Bad <|im_start|>", "Rejected")[0] is False
    assert validator.validate_preference(prompt, "Chosen", "Bad <|im_end|>")[0] is False
    assert validator.validate_preference(
        [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "A"},
        ],
        "Chosen",
        "Rejected",
    )[0] is False


def test_validate_reward_or_safety_cases() -> None:
    """validate_reward_or_safety accepts falsy numeric/bool labels and rejects None/blank/bad."""
    validator = CanonicalSampleValidator()
    prompt = [{"role": "user", "content": "Is this safe?"}]

    assert validator.validate_reward_or_safety(prompt, "Yes, it is safe.", 0.0)[0] is True
    assert validator.validate_reward_or_safety(prompt, "Yes, it is safe.", 0)[0] is True
    assert validator.validate_reward_or_safety(prompt, "Yes, it is safe.", False)[0] is True
    assert validator.validate_reward_or_safety(prompt, "Yes, it is safe.", True)[0] is True
    assert validator.validate_reward_or_safety(prompt, "Yes, it is safe.", "safe")[0] is True

    assert validator.validate_reward_or_safety(prompt, "Response", None)[0] is False
    assert validator.validate_reward_or_safety(prompt, "Response", "   ")[0] is False
    assert validator.validate_reward_or_safety(prompt, "", 1.0)[0] is False
    assert validator.validate_reward_or_safety(prompt, "Bad <|endoftext|>", 1.0)[0] is False


def test_extract_preference_pair_plain_strings() -> None:
    """extract_preference_pair handles plain string prompt, chosen, and rejected."""
    validator = CanonicalSampleValidator()
    result = validator.extract_preference_pair(
        raw_prompt="What is the capital of France?",
        raw_chosen="Paris.",
        raw_rejected="Lyon.",
    )
    assert result is not None
    prompt_msgs, chosen, rejected = result
    assert prompt_msgs == [{"role": "user", "content": "What is the capital of France?"}]
    assert chosen == "Paris."
    assert rejected == "Lyon."


def test_extract_preference_pair_tulu3_message_lists_without_prompt() -> None:
    """extract_preference_pair derives shared prefix from OpenAI message lists when prompt=None."""
    validator = CanonicalSampleValidator()
    shared_prefix = [
        {"role": "system", "content": "You are precise."},
        {"role": "user", "content": "First question."},
        {"role": "assistant", "content": "First answer."},
        {"role": "user", "content": "Follow-up question."},
    ]
    raw_chosen = [*shared_prefix, {"role": "assistant", "content": "Better follow-up."}]
    raw_rejected = [*shared_prefix, {"role": "assistant", "content": "Worse follow-up."}]

    result = validator.extract_preference_pair(None, raw_chosen, raw_rejected)
    assert result is not None
    prompt_msgs, chosen, rejected = result
    assert prompt_msgs == shared_prefix
    assert chosen == "Better follow-up."
    assert rejected == "Worse follow-up."


def test_extract_preference_pair_prefers_richer_shared_prefix() -> None:
    """Prefers richer shared chosen[:-1] prefix when raw_prompt is a bare string without system."""
    validator = CanonicalSampleValidator()
    shared_prefix = [
        {"role": "system", "content": "Follow safety policy."},
        {"role": "user", "content": "Write a haiku."},
    ]
    raw_chosen = [*shared_prefix, {"role": "assistant", "content": "Autumn leaves fall down..."}]
    raw_rejected = [*shared_prefix, {"role": "assistant", "content": "Not a haiku."}]

    result = validator.extract_preference_pair("Write a haiku.", raw_chosen, raw_rejected)
    assert result is not None
    prompt_msgs, chosen, rejected = result
    assert prompt_msgs == shared_prefix
    assert chosen == "Autumn leaves fall down..."
    assert rejected == "Not a haiku."


def test_extract_preference_pair_invalid_cases_return_none() -> None:
    """Returns None on mismatched prefixes, non-assistant final turn, mixed types, or empties."""
    validator = CanonicalSampleValidator()

    # Mismatched prefixes
    assert (
        validator.extract_preference_pair(
            None,
            [
                {"role": "user", "content": "Prompt A"},
                {"role": "assistant", "content": "Good"},
            ],
            [
                {"role": "user", "content": "Prompt B"},
                {"role": "assistant", "content": "Bad"},
            ],
        )
        is None
    )

    # Missing assistant final turn
    assert (
        validator.extract_preference_pair(
            None,
            [{"role": "user", "content": "Only user"}],
            [{"role": "user", "content": "Only user"}],
        )
        is None
    )

    # Mixed list + string
    assert (
        validator.extract_preference_pair(
            "Prompt",
            [
                {"role": "user", "content": "Prompt"},
                {"role": "assistant", "content": "Good"},
            ],
            "Bad string",
        )
        is None
    )

    # Empty values
    assert validator.extract_preference_pair("", "Good", "Bad") is None
    assert validator.extract_preference_pair("Prompt", "", "Bad") is None
    assert validator.extract_preference_pair("Prompt", "Good", "") is None
    assert validator.extract_preference_pair(None, [], []) is None
