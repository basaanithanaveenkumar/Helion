"""Unit tests for CodeExecutionReward isolated subprocess verification."""

import pytest

from helion.rl.rewards.code_execution_reward import CodeExecutionReward


def test_extract_code_fenced_and_raw() -> None:
    """extract_code extracts fenced Python blocks and falls back to raw code."""
    verifier = CodeExecutionReward()
    fenced = "Here is the solution:\n```python\ndef add(a, b):\n    return a + b\n```\n"
    assert verifier.extract_code(fenced).strip() == "def add(a, b):\n    return a + b"

    raw = "def add(a, b):\n    return a + b"
    assert verifier.extract_code(raw).strip() == raw


def test_score_and_detailed_pass_fail_syntax_timeout() -> None:
    """Passing code returns 1.0; assertion error, syntax error, and timeout return 0.0."""
    verifier = CodeExecutionReward(timeout_sec=2.0)
    test_suite = "assert add(2, 3) == 5"

    passed = verifier.score_detailed("def add(a, b): return a + b", test_suite)
    assert passed["reward"] == 1.0
    assert passed["status"] == "passed"
    assert verifier.score("def add(a, b): return a + b", test_suite) == 1.0

    failed = verifier.score_detailed("def add(a, b): return a - b", test_suite)
    assert failed["reward"] == 0.0
    assert verifier.score("def add(a, b): return a - b", test_suite) == 0.0

    syntax_err = verifier.score_detailed("def add(a, b) return a + b", test_suite)
    assert syntax_err["reward"] == 0.0

    short_verifier = CodeExecutionReward(timeout_sec=0.2)
    timed_out = short_verifier.score_detailed(
        "import time\ntime.sleep(2)\ndef add(a, b): return a + b",
        test_suite,
    )
    assert timed_out["reward"] == 0.0
    assert timed_out["status"] == "timeout"


@pytest.mark.parametrize("bad_timeout", [0.0, -1.0, True, False])
def test_constructor_rejects_invalid_timeout(bad_timeout: object) -> None:
    """Constructor rejects non-positive and boolean timeout_sec values."""
    with pytest.raises(ValueError):
        CodeExecutionReward(timeout_sec=bad_timeout)  # type: ignore[arg-type]


def test_score_batch_aligned_and_mismatch() -> None:
    """score_batch scores aligned lists and raises ValueError on length mismatch."""
    verifier = CodeExecutionReward(timeout_sec=2.0)
    scores = verifier.score_batch(
        ["def f(): return 1", "def f(): return 2"],
        ["assert f() == 1", "assert f() == 1"],
    )
    assert scores == [1.0, 0.0]

    with pytest.raises(ValueError):
        verifier.score_batch(["def f(): return 1"], ["assert f() == 1", "assert True"])
