"""Unit tests for TptThoughtFormatter."""

import pytest

from helion.core.registry import PROCESSORS
from helion.data.preprocessing.tpt_thought_formatter import TptThoughtFormatter


def test_registered_in_processors() -> None:
    """TptThoughtFormatter is registered under 'tpt_thought_formatter'."""
    assert PROCESSORS.get("tpt_thought_formatter") is TptThoughtFormatter


def test_append_and_prefix_placement() -> None:
    """Formats thought block in both append and prefix placements."""
    appender = TptThoughtFormatter(placement="append", augment_prob=1.0)
    prefixer = TptThoughtFormatter(placement="prefix", augment_prob=1.0)

    out_append = appender.format("Question?", "step 1")
    out_prefix = prefixer.format("Question?", "step 1")

    assert "<think>step 1</think>" in out_append
    assert out_append.startswith("Question?")
    assert out_append.endswith("<think>step 1</think>")

    assert "<think>step 1</think>" in out_prefix
    assert out_prefix.startswith("<think>step 1</think>")
    assert out_prefix.endswith("Question?")


def test_custom_tags() -> None:
    """Supports custom thought_start and thought_end tags."""
    fmt = TptThoughtFormatter(
        thought_start="<reason>",
        thought_end="</reason>",
        placement="append",
        augment_prob=1.0,
    )
    out = fmt.format("Hello", "world")
    assert "<reason>world</reason>" in out


@pytest.mark.parametrize("thought", [None, "", "   ", "\n\t  "])
def test_skips_empty_or_whitespace_thoughts(thought: str | None) -> None:
    """Returns text unchanged when thought is None, empty, or whitespace-only."""
    fmt = TptThoughtFormatter(augment_prob=1.0)
    assert fmt.format("Original text.", thought) == "Original text."


def test_augment_prob_zero_always_skips() -> None:
    """augment_prob=0.0 never inserts a thought block."""
    fmt = TptThoughtFormatter(augment_prob=0.0, seed=7)
    for i in range(20):
        assert fmt.format(f"Sample {i}", "thought") == f"Sample {i}"


def test_augment_prob_one_always_inserts() -> None:
    """augment_prob=1.0 always inserts a thought block."""
    fmt = TptThoughtFormatter(augment_prob=1.0, seed=7)
    for i in range(20):
        out = fmt.format(f"Sample {i}", "thought")
        assert "<think>thought</think>" in out


def test_fractional_prob_is_deterministic_for_same_seed() -> None:
    """Identical seeds produce identical sequences of augmented/skipped outputs."""
    fmt_a = TptThoughtFormatter(augment_prob=0.5, seed=123)
    fmt_b = TptThoughtFormatter(augment_prob=0.5, seed=123)
    outputs_a = [fmt_a.format(f"x{i}", "t") for i in range(30)]
    outputs_b = [fmt_b.format(f"x{i}", "t") for i in range(30)]
    assert outputs_a == outputs_b
    augmented_count = sum("<think>t</think>" in o for o in outputs_a)
    assert 0 < augmented_count < 30


@pytest.mark.parametrize(
    "kwargs",
    [
        {"augment_prob": -0.1},
        {"augment_prob": 1.1},
        {"augment_prob": True},
        {"placement": "middle"},
        {"thought_start": ""},
        {"thought_end": ""},
    ],
)
def test_invalid_init_raises_value_error(kwargs: dict[str, object]) -> None:
    """Invalid augment_prob, placement, or empty tags raise ValueError."""
    with pytest.raises(ValueError):
        TptThoughtFormatter(**kwargs)  # type: ignore[arg-type]
