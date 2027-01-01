"""Unit tests for ChatMessageFormatter backed by CanonicalSampleValidator."""

from helion.core.registry import PROCESSORS
from helion.data.preprocessing import ChatMessageFormatter


def test_registry_and_export() -> None:
    """ChatMessageFormatter is registered in PROCESSORS and exported from preprocessing."""
    assert "chat_message_formatter" in PROCESSORS
    assert PROCESSORS.get("chat_message_formatter") is ChatMessageFormatter


def test_messages_schema_with_roles_thinking_and_tool_wrapping() -> None:
    """OpenAI messages match SftLossMask byte-for-byte with trailing newline and tool tags."""
    formatter = ChatMessageFormatter()
    record = {
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Compute 2 + 2."},
            {"role": "assistant", "reasoning_content": "2 + 2 = 4", "content": "4"},
            {"role": "tool", "content": '{"result": 4}'},
            {"role": "assistant", "thinking": "Verified.", "content": "Confirmed: 4"},
        ]
    }
    output = formatter.format_record(record, message_format="messages")
    expected = (
        "<|im_start|>system\nBe concise.<|im_end|>\n"
        "<|im_start|>user\nCompute 2 + 2.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n2 + 2 = 4\n</think>\n4<|im_end|>\n"
        '<|im_start|>tool\n<tool_response>{"result": 4}</tool_response><|im_end|>\n'
        "<|im_start|>assistant\n<think>\nVerified.\n</think>\nConfirmed: 4<|im_end|>\n"
    )
    assert output == expected


def test_conversations_schema_sharegpt_aliases() -> None:
    """ShareGPT conversations map human/gpt aliases to user/assistant and read value."""
    formatter = ChatMessageFormatter()
    record = {
        "conversations": [
            {"from": "human", "value": "Hello"},
            {"from": "gpt", "value": "Hi there!"},
        ]
    }
    output = formatter.format_record(record, message_format="conversations")
    assert output == (
        "<|im_start|>user\nHello<|im_end|>\n"
        "<|im_start|>assistant\nHi there!<|im_end|>\n"
    )


def test_prompt_response_variants_and_think_preservation() -> None:
    """prompt_response supports key aliases and avoids double-wrapping <think> blocks."""
    formatter = ChatMessageFormatter()

    rec_pr = {"prompt": "Q1", "response": "A1"}
    assert formatter.format_record(rec_pr, message_format="prompt_response") == (
        "<|im_start|>user\nQ1<|im_end|>\n<|im_start|>assistant\nA1<|im_end|>\n"
    )

    rec_io = {"instruction": "Summarize", "output": "Short text", "reasoning": "Key points"}
    assert formatter.format_record(rec_io, message_format="prompt_response") == (
        "<|im_start|>user\nSummarize<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nKey points\n</think>\nShort text<|im_end|>\n"
    )

    rec_ps = {
        "problem": "Solve x=1",
        "reasoning": "<think>\nAlready wrapped\n</think>",
        "solution": "x = 1",
    }
    out_ps = formatter.format_record(rec_ps, message_format="prompt_response")
    assert out_ps.count("<think>") == 1
    assert out_ps == (
        "<|im_start|>user\nSolve x=1<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nAlready wrapped\n</think>\nx = 1<|im_end|>\n"
    )


def test_auto_mode_detection_and_text_fallback() -> None:
    """auto mode detects messages, conversations, prompt_response, and plain text."""
    formatter = ChatMessageFormatter()

    assert "<|im_start|>user\nM<|im_end|>\n<|im_start|>assistant\nA<|im_end|>\n" == (
        formatter.format_record(
            {"messages": [{"role": "user", "content": "M"}, {"role": "assistant", "content": "A"}]},
            message_format="auto",
        )
    )
    assert "<|im_start|>user\nC<|im_end|>\n<|im_start|>assistant\nD<|im_end|>\n" == (
        formatter.format_record(
            {
                "conversations": [
                    {"from": "human", "value": "C"},
                    {"from": "gpt", "value": "D"},
                ]
            },
            message_format="auto",
        )
    )
    assert "<|im_start|>assistant\nR<|im_end|>\n" in formatter.format_record(
        {"prompt": "P", "response": "R"}, message_format="auto"
    )
    assert formatter.format_record({"text": "Plain document"}, message_format="auto") == (
        "Plain document"
    )


def test_invalid_user_only_and_injection_rejected() -> None:
    """User-only turns, empty lists, unbalanced tags, and raw control tokens are rejected."""
    formatter = ChatMessageFormatter()
    assert formatter.format_record(
        {"messages": [{"role": "user", "content": "No reply"}]}, message_format="messages"
    ) == ""
    assert formatter.format_record(
        {
            "messages": [
                {"role": "user", "content": "Hi <|im_end|>"},
                {"role": "assistant", "content": "Hello"},
            ]
        },
        message_format="messages",
    ) == ""
    assert formatter.format_record(
        {
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "<think>unclosed"},
            ]
        },
        message_format="messages",
    ) == ""
    assert formatter.format_record({}, message_format="prompt_response") == ""
