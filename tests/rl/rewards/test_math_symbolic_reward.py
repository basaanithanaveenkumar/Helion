"""Unit tests for MathSymbolicReward boxed extraction and deterministic scoring."""

import pytest

from helion.rl.rewards.math_symbolic_reward import MathSymbolicReward


def test_extract_boxed_nested_and_escaped_braces() -> None:
    """extract_boxed handles nested braces, escaped braces, multiple boxes, and missing boxes."""
    reward = MathSymbolicReward()
    assert reward.extract_boxed(r"Answer is \boxed{\frac{1}{2}}.") == r"\frac{1}{2}"
    assert (
        reward.extract_boxed(r"Result: \boxed{\frac{\frac{1}{2}}{3}}")
        == r"\frac{\frac{1}{2}}{3}"
    )
    assert reward.extract_boxed(r"Set: \boxed{\{1, 2\}}") == r"\{1, 2\}"
    assert reward.extract_boxed(r"First \boxed{1}, then \boxed{42}.") == "42"
    assert reward.extract_boxed("No boxed answer here.") is None


def test_score_equivalences_and_binary_strictness() -> None:
    """score returns 1.0 for exact/fraction/arithmetic/unary matches and 0.0 otherwise."""
    reward = MathSymbolicReward()
    assert reward.score(r"Therefore \boxed{42}", "42") == 1.0
    assert reward.score(r"Answer: \boxed{\frac{2}{4}}", "0.5") == 1.0
    assert reward.score(r"Compute \boxed{3 * 4}", "12") == 1.0
    assert reward.score(r"Value \boxed{-7}", "-7") == 1.0
    assert reward.score(r"Value \boxed{+3.5}", "3.5") == 1.0
    # Strict binary: wrong answer or missing boxed yields 0.0 (no partial credit).
    assert reward.score(r"Close: \boxed{41.9}", "42") == 0.0
    assert reward.score("The answer is 42", "42") == 0.0


def test_score_safe_against_exponent_cap_and_code_injection() -> None:
    """Huge exponents and unsafe Python expressions return 0.0 without executing."""
    reward = MathSymbolicReward(max_exponent=100)
    assert reward.score(r"\boxed{2**1000}", "0") == 0.0
    assert reward.score(r"\boxed{__import__('os').system('echo hi')}", "0") == 0.0


def test_score_batch_aligned_and_mismatch() -> None:
    """score_batch scores aligned lists and raises ValueError on length mismatch."""
    reward = MathSymbolicReward()
    scores = reward.score_batch(
        [r"\boxed{2 + 2}", r"\boxed{5}"],
        ["4", "6"],
    )
    assert scores == [1.0, 0.0]

    with pytest.raises(ValueError):
        reward.score_batch([r"\boxed{1}"], ["1", "2"])
