"""Blind unit and integration tests for PromptTemplateRegistry (Section 10)."""

from pathlib import Path

import pytest

from helion.core.errors import ConfigSchemaError
from helion.core.registry import PROCESSORS
from helion.data.preprocessing import (
    ChatMessageFormatter,
    PromptTemplateRegistry,
    RlRecordFormatter,
)
from helion.data.tokenization.bpe_trainer import BpeTrainer
from helion.data.tokenization.helion_tokenizer import HelionTokenizer
from helion.data.tokenization.sft_loss_mask import SftLossMask

REPO_ROOT = Path(__file__).resolve().parents[3]
PROMPT_TEMPLATES_YAML = REPO_ROOT / "configs" / "data" / "prompt_templates.yaml"

EXPECTED_TEMPLATE_KEYS = (
    "english_default",
    "english_thinking",
    "math_sft",
    "math_rlvr",
    "code_sft",
    "code_rlvr",
    "agentic_tool",
    "safety_default",
)


@pytest.fixture
def registry() -> PromptTemplateRegistry:
    """Load PromptTemplateRegistry from the repo YAML config."""
    return PromptTemplateRegistry.from_yaml(PROMPT_TEMPLATES_YAML)


@pytest.fixture
def tokenizer() -> HelionTokenizer:
    """Build a small deterministic HelionTokenizer for SftLossMask integration checks."""
    corpus = [
        "system user assistant tool think plan answer solve math boxed code\n" * 12,
        "def add(a, b):\n    return a + b\n" * 12,
    ]
    tok, _ = BpeTrainer(vocab_size=576, min_frequency=2, seed=23).train(corpus)
    return tok


def test_registry_registration_and_yaml_loading(registry: PromptTemplateRegistry) -> None:
    """PromptTemplateRegistry is registered in PROCESSORS and loads all 8 canonical templates."""
    assert "prompt_template_registry" in PROCESSORS
    assert PROCESSORS.get("prompt_template_registry") is PromptTemplateRegistry

    for key in EXPECTED_TEMPLATE_KEYS:
        text = registry.resolve(key)
        assert isinstance(text, str) and text.strip(), f"Template {key!r} must be non-empty"


def test_resolve_none_named_and_invalid_keys(registry: PromptTemplateRegistry) -> None:
    """resolve() returns None for None, exact text for named keys, and raises on empty/unknown."""
    assert registry.resolve(None) is None

    math_sft = registry.resolve("math_sft")
    assert isinstance(math_sft, str) and len(math_sft) > 0
    assert registry.resolve("math_sft", domain="code", stream_type="rlvr") == math_sft

    with pytest.raises(ConfigSchemaError):
        registry.resolve("")

    with pytest.raises(ConfigSchemaError):
        registry.resolve("does_not_exist_template")


def test_resolve_auto_domain_and_stream_routing(registry: PromptTemplateRegistry) -> None:
    """resolve('auto') routes domain, stream_type, and has_thinking to the expected templates."""
    math_rlvr = registry.resolve("auto", domain="math", stream_type="rlvr")
    assert math_rlvr == registry.resolve("math_rlvr")
    assert math_rlvr is not None and "\\boxed{" in math_rlvr

    assert registry.resolve("auto", domain="code", stream_type="rlvr") == registry.resolve(
        "code_rlvr"
    )
    assert registry.resolve("auto", domain="math", stream_type=None) == registry.resolve(
        "math_sft"
    )
    assert registry.resolve("auto", domain="code", stream_type=None) == registry.resolve(
        "code_sft"
    )

    agentic = registry.resolve("auto", domain="agentic")
    assert agentic == registry.resolve("agentic_tool")
    assert agentic is not None and "<tool_call>" in agentic

    assert registry.resolve("auto", domain="safety") == registry.resolve("safety_default")

    eng_thinking = registry.resolve("auto", domain="english", has_thinking=True)
    assert eng_thinking == registry.resolve("english_thinking")
    assert eng_thinking is not None and "<think>" in eng_thinking

    eng_default = registry.resolve("auto", domain="english", has_thinking=False)
    assert eng_default == registry.resolve("english_default")


def test_ensure_system_prompt_behavior(registry: PromptTemplateRegistry) -> None:
    """ensure_system_prompt handles empty lists, preserves existing system turns, and prepends."""
    assert registry.ensure_system_prompt([], template="auto", domain="math") == []

    # Preserves existing system turn without duplicating it.
    with_system = [
        {"role": "system", "content": "Native system prompt."},
        {"role": "user", "content": "2 + 2?"},
    ]
    preserved = registry.ensure_system_prompt(with_system, template="auto", domain="math")
    assert preserved == with_system
    assert preserved is not with_system
    assert sum(1 for m in preserved if m["role"] == "system") == 1

    # Prepends resolved system turn when absent without mutating caller's list.
    without_system = [{"role": "user", "content": "Solve x + 1 = 3."}]
    prepended = registry.ensure_system_prompt(without_system, template="auto", domain="math")
    expected_sys = registry.resolve("math_sft")
    assert len(without_system) == 1
    assert prepended == [
        {"role": "system", "content": expected_sys},
        {"role": "user", "content": "Solve x + 1 = 3."},
    ]

    # template=None leaves messages unchanged.
    unchanged = registry.ensure_system_prompt(without_system, template=None, domain="math")
    assert unchanged == without_system


def test_chat_message_formatter_integration_and_sft_loss_mask(
    registry: PromptTemplateRegistry,
    tokenizer: HelionTokenizer,
) -> None:
    """ChatMessageFormatter keeps default backward compatibility and aligns with SftLossMask."""
    record_no_sys = {
        "messages": [
            {"role": "user", "content": "Compute 3 + 4."},
            {"role": "assistant", "content": "7"},
        ]
    }
    record_with_sys = {
        "messages": [
            {"role": "system", "content": "Custom native system."},
            {"role": "user", "content": "Compute 3 + 4."},
            {"role": "assistant", "content": "7"},
        ]
    }

    # Backward compatibility: default prompt_template=None does not inject a system turn.
    default_fmt = ChatMessageFormatter()
    default_out = default_fmt.format_record(record_no_sys, message_format="messages")
    assert "<|im_start|>system\n" not in default_out

    # Auto template with domain="math" prepends math_sft when missing.
    math_fmt = ChatMessageFormatter(prompt_template="auto", domain="math")
    math_out = math_fmt.format_record(record_no_sys, message_format="messages")
    expected_sys = registry.resolve("math_sft")
    assert expected_sys is not None
    assert math_out.startswith(f"<|im_start|>system\n{expected_sys}<|im_end|>\n")

    # Preserves native system prompt when already present.
    native_out = math_fmt.format_record(record_with_sys, message_format="messages")
    assert native_out.count("<|im_start|>system\n") == 1
    assert native_out.startswith("<|im_start|>system\nCustom native system.<|im_end|>\n")

    # Rendered ChatML matches SftLossMask and masks the prepended system turn with -100.
    masker = SftLossMask(tokenizer=tokenizer)
    expected_messages = [
        {"role": "system", "content": expected_sys},
        {"role": "user", "content": "Compute 3 + 4."},
        {"role": "assistant", "content": "7"},
    ]
    encoded = masker.encode_conversation(expected_messages)
    input_ids = encoded["input_ids"]
    labels = encoded["labels"]

    im_start_id = tokenizer.encode_special("<|im_start|>")
    im_end_id = tokenizer.encode_special("<|im_end|>")
    im_start_positions = [i for i, tid in enumerate(input_ids) if tid == im_start_id]
    im_end_positions = [i for i, tid in enumerate(input_ids) if tid == im_end_id]

    assert len(im_start_positions) == 3
    assert len(im_end_positions) == 3
    # Entire system turn (from first <|im_start|> through first <|im_end|>) is masked to -100.
    assert all(
        labels[i] == SftLossMask.IGNORE_INDEX
        for i in range(im_start_positions[0], im_end_positions[0] + 1)
    )
    # Assistant reply tokens remain unmasked.
    unmasked_text = tokenizer.decode([t for t in labels if t != -100], skip_special_tokens=True)
    assert "7" in unmasked_text
    assert expected_sys not in unmasked_text


def test_rl_record_formatter_integration_all_streams(registry: PromptTemplateRegistry) -> None:
    """RlRecordFormatter respects prompt_template=None and prepends templates on all RL streams."""
    # Default prompt_template=None leaves prompts without a system turn untouched.
    rlvr_default = RlRecordFormatter(domain="math", rl_stream_type="rlvr")
    out_default = rlvr_default.format_record({"prompt": "Solve 2x=6", "ground_truth": "3"})
    assert out_default is not None
    assert all(m["role"] != "system" for m in out_default["messages"])
    assert "<|im_start|>system\n" not in out_default["prompt"]

    # RLVR (math) -> math_rlvr
    rlvr_auto = RlRecordFormatter(domain="math", rl_stream_type="rlvr", prompt_template="auto")
    out_rlvr = rlvr_auto.format_record({"prompt": "Solve 2x=6", "ground_truth": "3"})
    math_rlvr = registry.resolve("math_rlvr")
    assert out_rlvr is not None
    assert out_rlvr["messages"][0] == {"role": "system", "content": math_rlvr}
    assert out_rlvr["prompt"].startswith(f"<|im_start|>system\n{math_rlvr}<|im_end|>\n")

    # Preference -> prepends system turn
    pref_auto = RlRecordFormatter(
        domain="english", rl_stream_type="preference", prompt_template="auto"
    )
    out_pref = pref_auto.format_record(
        {"prompt": "Explain water.", "chosen": "H2O.", "rejected": "No idea."}
    )
    assert out_pref is not None
    assert out_pref["messages"][0]["role"] == "system"
    assert out_pref["prompt"].startswith(
        f"<|im_start|>system\n{out_pref['messages'][0]['content']}<|im_end|>\n"
    )

    # Reward model -> prepends system turn
    rm_auto = RlRecordFormatter(
        domain="english", rl_stream_type="reward_model", prompt_template="auto"
    )
    out_rm = rm_auto.format_record(
        {"prompt": "Explain gravity.", "chosen": "Curvature.", "rejected": "Magic."}
    )
    assert out_rm is not None
    assert out_rm["messages"][0]["role"] == "system"
    assert out_rm["prompt"].startswith(
        f"<|im_start|>system\n{out_rm['messages'][0]['content']}<|im_end|>\n"
    )

    # Safety -> safety_default
    safety_auto = RlRecordFormatter(
        domain="safety", rl_stream_type="safety", prompt_template="auto"
    )
    out_safety = safety_auto.format_record(
        {"prompt": "Harmful ask", "chosen": "I cannot help.", "rejected": "Sure..."}
    )
    safety_tmpl = registry.resolve("safety_default")
    assert out_safety is not None
    assert out_safety["messages"][0] == {"role": "system", "content": safety_tmpl}
    assert out_safety["prompt"].startswith(f"<|im_start|>system\n{safety_tmpl}<|im_end|>\n")

    # Preserves existing native system turn untouched.
    out_native = rlvr_auto.format_record(
        {
            "messages": [
                {"role": "system", "content": "Keep my system prompt."},
                {"role": "user", "content": "Solve 2x=6"},
            ],
            "ground_truth": "3",
        }
    )
    assert out_native is not None
    assert sum(1 for m in out_native["messages"] if m["role"] == "system") == 1
    assert out_native["messages"][0] == {"role": "system", "content": "Keep my system prompt."}
    assert out_native["prompt"].startswith(
        "<|im_start|>system\nKeep my system prompt.<|im_end|>\n"
    )
