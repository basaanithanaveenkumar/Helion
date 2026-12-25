"""Unit tests for FimFormatter."""

import pytest

from helion.core.registry import PROCESSORS
from helion.data.preprocessing.fim_formatter import FimFormatter


def test_fim_formatter_registered() -> None:
    """FimFormatter is registered in PROCESSORS as 'fim_formatter'."""
    assert PROCESSORS.get("fim_formatter") is FimFormatter


def test_fim_formatter_skips_non_code_and_short_texts() -> None:
    """Non-code domains and texts shorter than 3 chars are returned untouched."""
    formatter = FimFormatter(fim_rate=1.0, spm_rate=0.0, seed=0)
    sample = "def add(a, b):\n    return a + b\n"

    assert formatter.format(sample, domain="web") == sample
    assert formatter.format(sample, domain="math") == sample
    assert formatter.format("", domain="code") == ""
    assert formatter.format("a", domain="code") == "a"
    assert formatter.format("ab", domain="code") == "ab"


def test_fim_formatter_zero_rate_leaves_code_untouched() -> None:
    """fim_rate=0.0 never transforms code documents."""
    formatter = FimFormatter(fim_rate=0.0, spm_rate=0.5, seed=7)
    sample = "for i in range(10):\n    print(i)\n"
    for _ in range(10):
        assert formatter.format(sample, domain="code") == sample


def test_fim_formatter_psm_exact_format_and_roundtrip() -> None:
    """fim_rate=1.0, spm_rate=0.0 produces exact PSM format that round-trips."""
    formatter = FimFormatter(fim_rate=1.0, spm_rate=0.0, seed=123)
    text = "def square(x):\n    return x * x\n"

    formatted = formatter.format(text, domain="code")
    assert formatted.startswith(formatter.prefix_token)
    assert formatter.suffix_token in formatted
    assert formatter.middle_token in formatted

    after_prefix = formatted.removeprefix(formatter.prefix_token)
    prefix, rest = after_prefix.split(formatter.suffix_token, maxsplit=1)
    suffix, middle = rest.split(formatter.middle_token, maxsplit=1)

    assert len(prefix) > 0
    assert len(middle) > 0
    assert len(suffix) > 0
    assert prefix + middle + suffix == text
    assert formatted == (
        f"{formatter.prefix_token}{prefix}"
        f"{formatter.suffix_token}{suffix}"
        f"{formatter.middle_token}{middle}"
    )


def test_fim_formatter_spm_exact_format_and_roundtrip() -> None:
    """fim_rate=1.0, spm_rate=1.0 produces exact SPM format that round-trips."""
    formatter = FimFormatter(fim_rate=1.0, spm_rate=1.0, seed=123)
    text = "def square(x):\n    return x * x\n"

    formatted = formatter.format(text, domain="code")
    expected_head = f"{formatter.prefix_token}{formatter.suffix_token}"
    assert formatted.startswith(expected_head)
    assert formatter.middle_token in formatted

    body = formatted.removeprefix(expected_head)
    suffix, prefix_and_middle = body.split(formatter.middle_token, maxsplit=1)

    assert len(suffix) > 0
    assert len(prefix_and_middle) > 0
    assert prefix_and_middle + suffix == text
    assert formatted == (
        f"{formatter.prefix_token}{formatter.suffix_token}{suffix}"
        f"{formatter.middle_token}{prefix_and_middle}"
    )


def test_fim_formatter_deterministic_with_same_seed() -> None:
    """Two formatters with the same seed produce identical outputs."""
    docs = [
        "x = 1 + 2 + 3",
        "def foo():\n    return 42\n",
        "class Bar:\n    pass\n",
    ]
    fmt_a = FimFormatter(fim_rate=0.8, spm_rate=0.5, seed=99)
    fmt_b = FimFormatter(fim_rate=0.8, spm_rate=0.5, seed=99)

    outputs_a = [fmt_a.format(doc, domain="code") for doc in docs]
    outputs_b = [fmt_b.format(doc, domain="code") for doc in docs]
    assert outputs_a == outputs_b


@pytest.mark.parametrize("bad_rate", [-0.01, 1.01])
def test_fim_formatter_rejects_invalid_rates(bad_rate: float) -> None:
    """Invalid fim_rate or spm_rate outside [0.0, 1.0] raises ValueError."""
    with pytest.raises(ValueError, match="fim_rate"):
        FimFormatter(fim_rate=bad_rate)
    with pytest.raises(ValueError, match="spm_rate"):
        FimFormatter(spm_rate=bad_rate)
