"""Unit tests for ChatMessageFormatter."""

from helion.core.registry import PROCESSORS
from helion.data.preprocessing import ChatMessageFormatter


def test_registry_and_export() -> None:
    """ChatMessageFormatter is registered in PROCESSORS and exported from preprocessing."""
    assert "chat_message_formatter" in PROCESSORS
    assert PROCESSORS.get("chat_message_formatter") is ChatMessageFormatter


def test_messages_schema_with_roles_and_thinking() -> None:
    """OpenAI-style messages preserve system/user/assistant/tool roles and wrap reasoning."""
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
    expected = "\n".join(
        [
            "<|im_start|>system\nBe concise.<|im_end|>",
            "<|im_start|>user\nCompute 2 + 2.<|im_end|>",
            "<|im_start|>assistant\n<think>\n2 + 2 = 4\n</think>\n4<|im_end|>",
            '<|im_start|>tool\n{"result": 4}<|im_end|>',
            "<|im_start|>assistant\n<think>\nVerified.\n</think>\nConfirmed: 4<|im_end|>",
        ]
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
        "<|im_start|>assistant\nHi there!<|im_end|>"
    )


def test_prompt_response_variants_and_think_preservation() -> None:
    """prompt_response supports key aliases and avoids double-wrapping <think> blocks."""
    formatter = ChatMessageFormatter()

    rec_pr = {"prompt": "Q1", "response": "A1"}
    assert formatter.format_record(rec_pr, message_format="prompt_response") == (
        "<|im_start|>user\nQ1<|im_end|>\n<|im_start|>assistant\nA1<|im_end|>"
    )

    rec_io = {"instruction": "Summarize", "output": "Short text", "reasoning": "Key points"}
    assert formatter.format_record(rec_io, message_format="prompt_response") == (
        "<|im_start|>user\nSummarize<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nKey points\n</think>\nShort text<|im_end|>"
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
        "<|im_start|>assistant\n<think>\nAlready wrapped\n</think>\nx = 1<|im_end|>"
    )


def test_auto_mode_detection_and_text_fallback() -> None:
    """auto mode detects messages, conversations, prompt_response, and plain text."""
    formatter = ChatMessageFormatter()

    assert "<|im_start|>user\nM<|im_end|>" in formatter.format_record(
        {"messages": [{"role": "user", "content": "M"}]}, message_format="auto"
    )
    assert "<|im_start|>user\nC<|im_end|>" in formatter.format_record(
        {"conversations": [{"from": "human", "value": "C"}]}, message_format="auto"
    )
    assert "<|im_start|>assistant\nR<|im_end|>" in formatter.format_record(
        {"prompt": "P", "response": "R"}, message_format="auto"
    )
    assert formatter.format_record({"text": "Plain document"}, message_format="auto") == (
        "Plain document"
    )


def test_empty_and_non_dict_items_skipped_gracefully() -> None:
    """Non-dict entries and empty-content items are ignored without raising."""
    formatter = ChatMessageFormatter()
    record = {
        "messages": [
            "not-a-dict",
            None,
            123,
            {"role": "user", "content": "   "},
            {"role": "user", "content": None},
            {"role": "assistant", "content": "Valid reply"},
        ]
    }
    assert formatter.format_record(record, message_format="messages") == (
        "<|im_start|>assistant\nValid reply<|im_end|>"
    )
    assert formatter.format_record({}, message_format="prompt_response") == ""
