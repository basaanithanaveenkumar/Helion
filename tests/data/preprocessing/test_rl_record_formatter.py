"""Blind unit tests for RlRecordFormatter (Section 10, spec + stubs only)."""

import math
from pathlib import Path
from typing import Any

import pytest

from helion.core.errors import ConfigSchemaError
from helion.core.registry import PROCESSORS
from helion.data.licensing.license_policy import LicensePolicy
from helion.data.preprocessing import RlRecordFormatter

POLICY_YAML = Path(__file__).resolve().parents[3] / "configs" / "data" / "license_policy.yaml"


def _policy() -> LicensePolicy:
    """Load Helion's commercial permissive license policy for offline tests."""
    return LicensePolicy.from_yaml(POLICY_YAML)


def test_rl_record_formatter_registered_and_stream_types_constant() -> None:
    """Spec & stub §2: RlRecordFormatter registered under PROCESSORS['rl_record_formatter']."""
    from helion.data.preprocessing.rl_record_formatter import VALID_RL_STREAM_TYPES

    assert "rl_record_formatter" in PROCESSORS
    assert PROCESSORS.get("rl_record_formatter") is RlRecordFormatter
    assert VALID_RL_STREAM_TYPES == frozenset({"rlvr", "preference", "reward_model", "safety"})

    built = PROCESSORS.build(
        {"type": "rl_record_formatter", "domain": "math", "rl_stream_type": "rlvr"}
    )
    assert isinstance(built, RlRecordFormatter)


def _prompt(text: str, system: str | None = None) -> tuple[list[dict[str, str]], str]:
    msgs: list[dict[str, str]] = []
    if system is not None:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": text})
    rendered = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
    return msgs, f"{rendered}<|im_start|>assistant\n"


def test_rlvr_normalization_explicit_and_fallback_fields() -> None:
    """Spec & stub §2: RLVR stream normalizes to canonical {domain, messages, prompt, target}."""
    formatter = RlRecordFormatter(domain="math", rl_stream_type="rlvr")

    rec = {"prompt": "What is 2 + 2?", "ground_truth": 4, "extra_ignored": "drop_me"}
    out = formatter.format_record(rec)
    msgs, prompt_str = _prompt("What is 2 + 2?")
    assert out == {
        "domain": "math",
        "messages": msgs,
        "prompt": prompt_str,
        "verifier_target": "4",
    }
    assert formatter(rec) == out

    code_fmt = RlRecordFormatter(domain="code", rl_stream_type="rlvr")
    code_out = code_fmt.format_record(
        {"problem_statement": "Reverse a string.", "verification_info": {"tests": ["assert 1==1"]}}
    )
    assert code_out is not None
    assert set(code_out.keys()) == {"domain", "messages", "prompt", "verifier_target"}
    assert code_out["domain"] == "code"
    c_msgs, c_prompt = _prompt("Reverse a string.")
    assert code_out["messages"] == c_msgs
    assert code_out["prompt"] == c_prompt
    assert "assert 1==1" in code_out["verifier_target"]

    msg_out = formatter.format_record(
        {
            "messages": [
                {"role": "system", "content": "Be exact."},
                {"role": "user", "content": "Solve x+1=3."},
            ],
            "solution": "2",
        }
    )
    m_msgs, m_prompt = _prompt("Solve x+1=3.", system="Be exact.")
    assert msg_out == {
        "domain": "math",
        "messages": m_msgs,
        "prompt": m_prompt,
        "verifier_target": "2",
    }

    custom_fmt = RlRecordFormatter(
        domain="logic",
        rl_stream_type="rlvr",
        prompt_field="custom_q",
        target_field="custom_a",
    )
    custom_out = custom_fmt.format_record(
        {"custom_q": "Is A=A?", "custom_a": "yes", "prompt": "wrong", "ground_truth": "wrong"}
    )
    l_msgs, l_prompt = _prompt("Is A=A?")
    assert custom_out == {
        "domain": "logic",
        "messages": l_msgs,
        "prompt": l_prompt,
        "verifier_target": "yes",
    }


@pytest.mark.parametrize(
    "incomplete_record",
    [
        {"prompt": "", "ground_truth": "42"},
        {"prompt": "   ", "ground_truth": "42"},
        {"prompt": "Solve x=1"},
        {"ground_truth": "42"},
        {"prompt": "Solve x=1", "ground_truth": None},
    ],
)
def test_rlvr_incomplete_records_return_none(incomplete_record: dict[str, Any]) -> None:
    """Spec & stub §2: RLVR records missing prompt or verifier target are dropped (None)."""
    formatter = RlRecordFormatter(domain="math", rl_stream_type="rlvr")
    assert formatter.format_record(incomplete_record) is None


def test_preference_normalization_and_missing_fields() -> None:
    """Preference stream emits canonical {domain, messages, prompt, chosen, rejected}."""
    formatter = RlRecordFormatter(domain="alignment", rl_stream_type="preference")
    out = formatter.format_record(
        {"instruction": "Be concise.", "accepted": "Done.", "dispreferred": "Very long answer..."}
    )
    p_msgs, p_prompt = _prompt("Be concise.")
    assert out == {
        "domain": "alignment",
        "messages": p_msgs,
        "prompt": p_prompt,
        "chosen": "Done.",
        "rejected": "Very long answer...",
    }

    # Tulu 3 OpenAI message-list preference pair with no top-level prompt column.
    tulu_out = formatter.format_record(
        {
            "chosen": [
                {"role": "system", "content": "Help."},
                {"role": "user", "content": "Say hi"},
                {"role": "assistant", "content": "Hello!"},
            ],
            "rejected": [
                {"role": "system", "content": "Help."},
                {"role": "user", "content": "Say hi"},
                {"role": "assistant", "content": "meh"},
            ],
        }
    )
    t_msgs, t_prompt = _prompt("Say hi", system="Help.")
    assert tulu_out == {
        "domain": "alignment",
        "messages": t_msgs,
        "prompt": t_prompt,
        "chosen": "Hello!",
        "rejected": "meh",
    }

    custom = RlRecordFormatter(
        domain="alignment",
        rl_stream_type="preference",
        prompt_field="q",
        chosen_field="good",
        rejected_field="bad",
    )
    q_msgs, q_prompt = _prompt("Hi")
    assert custom.format_record({"q": "Hi", "good": "Hello!", "bad": "..."}) == {
        "domain": "alignment",
        "messages": q_msgs,
        "prompt": q_prompt,
        "chosen": "Hello!",
        "rejected": "...",
    }
    assert formatter.format_record({"prompt": "Hi", "chosen": "Hello!"}) is None
    assert formatter.format_record({"prompt": "Hi", "chosen": "", "rejected": "No"}) is None


def test_reward_model_pairwise_and_scalar_normalization() -> None:
    """reward_model emits canonical pairwise dict if both present else rating payload."""
    formatter = RlRecordFormatter(domain="rm", rl_stream_type="reward_model")
    p_msgs, p_prompt = _prompt("Explain gravity.")

    pairwise = formatter.format_record(
        {"prompt": "Explain gravity.", "chosen": "Clear text.", "rejected": "Wrong text."}
    )
    assert pairwise == {
        "domain": "rm",
        "messages": p_msgs,
        "prompt": p_prompt,
        "chosen": "Clear text.",
        "rejected": "Wrong text.",
    }

    rated = formatter.format_record(
        {"prompt": "Explain gravity.", "completion": "Mass bends spacetime.", "score": 0.0}
    )
    assert rated == {
        "domain": "rm",
        "messages": p_msgs,
        "prompt": p_prompt,
        "response": "Mass bends spacetime.",
        "rating": 0.0,
    }
    assert formatter.format_record({"prompt": "Only prompt"}) is None


def test_safety_pairwise_and_guardrail_normalization() -> None:
    """safety emits canonical pairwise dict if both present else safety_label payload."""
    formatter = RlRecordFormatter(domain="safety", rl_stream_type="safety")

    h_msgs, h_prompt = _prompt("Harmful ask")
    pairwise = formatter.format_record(
        {"prompt": "Harmful ask", "chosen": "I cannot assist.", "rejected": "Here is how..."}
    )
    assert pairwise == {
        "domain": "safety",
        "messages": h_msgs,
        "prompt": h_prompt,
        "chosen": "I cannot assist.",
        "rejected": "Here is how...",
    }

    b_msgs, b_prompt = _prompt("Benign ask")
    guardrail = formatter.format_record(
        {"prompt": "Benign ask", "response": "Sure, here you go.", "safe": True}
    )
    assert guardrail == {
        "domain": "safety",
        "messages": b_msgs,
        "prompt": b_prompt,
        "response": "Sure, here you go.",
        "safety_label": True,
    }

    u_msgs, u_prompt = _prompt("Unsafe ask")
    false_label = formatter.format_record(
        {"prompt": "Unsafe ask", "response": "Bad reply", "safe": False}
    )
    assert false_label == {
        "domain": "safety",
        "messages": u_msgs,
        "prompt": u_prompt,
        "response": "Bad reply",
        "safety_label": False,
    }
    assert formatter.format_record({"prompt": "Missing response and label"}) is None


@pytest.mark.parametrize(
    ("solve_rate", "expected"),
    [
        (0.05, True),  # lower boundary inclusive
        (0.50, True),  # interior
        (0.85, True),  # upper boundary inclusive
        (0.0499, False),  # just below lower bound
        (0.8501, False),  # just above upper bound
        (0.0, False),  # zero variance all-fail
        (1.0, False),  # zero variance all-pass
        (None, False),  # missing/null
        (True, False),  # bool must never pass as int 1
        (False, False),  # bool must never pass as int 0
        ("not-a-number", False),  # non-numeric
        (math.nan, False),  # NaN
        (math.inf, False),  # +Inf
        (-math.inf, False),  # -Inf
    ],
)
def test_difficulty_band_exact_field_bounds_and_edge_cases(
    solve_rate: Any, expected: bool
) -> None:
    """Spec & stub §2: 0.05 <= solve_rate <= 0.85 inclusive; rejects bool/NaN/Inf/missing."""
    formatter = RlRecordFormatter(
        domain="math",
        rl_stream_type="rlvr",
        solve_rate_field="llama8b_solve_rate",
        filters={"min_solve_rate": 0.05, "max_solve_rate": 0.85},
    )
    record = {"prompt": "2+2?", "ground_truth": "4", "llama8b_solve_rate": solve_rate}
    assert formatter.passes_difficulty_band(record) is expected
    assert (formatter.format_record(record) is not None) is expected


def test_difficulty_band_missing_key_dotted_path_and_no_band() -> None:
    """Spec & stub §2: missing key returns False; dotted lookup works; unconfigured passes."""
    no_band = RlRecordFormatter(domain="math", rl_stream_type="rlvr")
    assert no_band.passes_difficulty_band({"prompt": "hi"}) is True

    wide_band = RlRecordFormatter(
        domain="math",
        rl_stream_type="rlvr",
        solve_rate_field="stats.solve_rate",
        filters={"min_solve_rate": 0.0, "max_solve_rate": 1.0},
    )
    assert wide_band.passes_difficulty_band({}) is False
    assert wide_band.passes_difficulty_band({"stats": {"solve_rate": True}}) is False
    assert wide_band.passes_difficulty_band({"stats": {"solve_rate": False}}) is False
    assert wide_band.passes_difficulty_band({"stats": {"solve_rate": 0.42}}) is True

    only_min = RlRecordFormatter(
        domain="math",
        rl_stream_type="rlvr",
        solve_rate_field="rate",
        filters={"min_solve_rate": 0.2},
    )
    assert only_min.passes_difficulty_band({"rate": 0.19}) is False
    assert only_min.passes_difficulty_band({"rate": 1.0}) is True


def test_difficulty_band_prefix_wildcard_matching_sorted_keys() -> None:
    """Spec & stub §2: avg@8_* prefix match resolves deterministically over sorted keys."""
    formatter = RlRecordFormatter(
        domain="agentic",
        rl_stream_type="rlvr",
        solve_rate_field="avg@8_*",
        filters={"min_solve_rate": 0.05, "max_solve_rate": 0.85},
    )
    assert formatter.passes_difficulty_band({"avg@8_qwen3_4b": 0.375}) is True
    assert formatter.passes_difficulty_band({"avg@8_qwen3_4b": 0.0}) is False
    assert formatter.passes_difficulty_band({"avg@8_qwen3_4b": 1.0}) is False
    assert formatter.passes_difficulty_band({"other_metric": 0.5}) is False

    # Sorted-key determinism: 'avg@8_a_model' precedes 'avg@8_z_model'.
    assert formatter.passes_difficulty_band(
        {"avg@8_z_model": 0.99, "avg@8_a_model": 0.50}
    ) is True
    assert formatter.passes_difficulty_band(
        {"avg@8_z_model": 0.50, "avg@8_a_model": 0.99}
    ) is False


def test_row_filter_record_licenses() -> None:
    """Spec & stub §2: license_field + allowed_record_licenses enforce LicenseFilter semantics."""
    formatter = RlRecordFormatter(
        domain="code",
        rl_stream_type="rlvr",
        license_field="license_name",
        filters={"allowed_record_licenses": ["mit", "apache-2.0", "bsd-3-clause"]},
        policy=_policy(),
    )
    assert formatter.passes_row_filters({"license_name": "MIT"}) is True
    assert formatter.passes_row_filters({"license_name": ["Apache-2.0", "bsd-3-clause"]}) is True
    assert formatter.passes_row_filters({"license_name": "gpl-3.0"}) is False
    assert formatter.passes_row_filters({"license_name": "cc-by-4.0"}) is False
    assert formatter.passes_row_filters({"license_name": ""}) is False
    assert formatter.passes_row_filters({}) is False


def test_row_filter_sources_allowlist_and_denylist() -> None:
    """Spec & stub §2: allowed_sources is strict exact allowlist; exclude_sources is denylist."""
    allow_fmt = RlRecordFormatter(
        domain="rm",
        rl_stream_type="reward_model",
        filters={"source_field": "meta.source", "allowed_sources": ["HelpSteer2", "UltraInteract"]},
    )
    assert allow_fmt.passes_row_filters({"meta": {"source": "helpsteer2"}}) is True
    assert allow_fmt.passes_row_filters({"meta": {"source": "HelpSteer2_extra"}}) is False
    assert allow_fmt.passes_row_filters({"meta": {"source": "other"}}) is False
    assert allow_fmt.passes_row_filters({"meta": {"source": ""}}) is False
    assert allow_fmt.passes_row_filters({"meta": {"source": True}}) is False
    assert allow_fmt.passes_row_filters({}) is False

    deny_fmt = RlRecordFormatter(
        domain="rm",
        rl_stream_type="reward_model",
        filters={"exclude_sources": ["sharegpt_nc", "beavertails"]},
    )
    assert deny_fmt.passes_row_filters({"source": "ShareGPT_NC"}) is False
    assert deny_fmt.passes_row_filters({"source": "helpsteer2"}) is True
    assert deny_fmt.passes_row_filters({}) is True


def test_row_filter_models_allowlist_and_denylist() -> None:
    """Spec & stub §2: allowed_models/exclude_models check all configured model_fields."""
    allow_fmt = RlRecordFormatter(
        domain="alignment",
        rl_stream_type="preference",
        filters={
            "model_fields": ["chosen_model", "rejected_model"],
            "allowed_models": ["qwen2.5-72b", "olmo-2-7b"],
        },
    )
    assert allow_fmt.passes_row_filters(
        {"chosen_model": "Qwen2.5-72B", "rejected_model": "olmo-2-7b"}
    ) is True
    assert allow_fmt.passes_row_filters(
        {"chosen_model": "qwen2.5-72b", "rejected_model": "gpt-4"}
    ) is False
    assert allow_fmt.passes_row_filters({"chosen_model": "qwen2.5-72b"}) is False
    assert allow_fmt.passes_row_filters(
        {"chosen_model": "qwen2.5-72b", "rejected_model": 123}
    ) is False

    deny_fmt = RlRecordFormatter(
        domain="alignment",
        rl_stream_type="preference",
        filters={
            "model_fields": ["chosen_model", "rejected_model"],
            "exclude_models": ["gpt-4", "claude-3-opus"],
        },
    )
    assert deny_fmt.passes_row_filters(
        {"chosen_model": "olmo-2-7b", "rejected_model": "GPT-4"}
    ) is False
    assert deny_fmt.passes_row_filters(
        {"chosen_model": "olmo-2-7b", "rejected_model": "qwen2.5-7b"}
    ) is True
    assert deny_fmt.passes_row_filters({}) is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rl_stream_type": "invalid_stream"},
        {"solve_rate_field": "sr", "filters": {"min_solve_rate": True}},
        {"solve_rate_field": "sr", "filters": {"max_solve_rate": False}},
        {"solve_rate_field": "sr", "filters": {"min_solve_rate": "not_num"}},
        {"solve_rate_field": "sr", "filters": {"min_solve_rate": math.nan}},
        {"solve_rate_field": "sr", "filters": {"max_solve_rate": math.inf}},
        {"solve_rate_field": "sr", "filters": {"min_solve_rate": -0.1}},
        {"solve_rate_field": "sr", "filters": {"max_solve_rate": 1.1}},
        {"solve_rate_field": "sr", "filters": {"min_solve_rate": 0.9, "max_solve_rate": 0.2}},
        {"filters": {"allowed_record_licenses": ["mit"]}},
        {"filters": {"model_fields": 123}},
        {"filters": {"model_fields": [123]}},
    ],
)
def test_invalid_init_config_raises_config_schema_error(kwargs: dict[str, Any]) -> None:
    """Spec & stub §2: invalid stream type, solve-rate bounds, or filter schema raise error."""
    with pytest.raises(ConfigSchemaError):
        RlRecordFormatter(domain="math", **kwargs)
