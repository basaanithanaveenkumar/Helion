"""Unit tests for the abstract AgentEnvironment interface."""

from typing import Any

import pytest

from helion.rl.policies.agent_environment import AgentEnvironment


class _DummyEnvironment(AgentEnvironment):
    """Minimal concrete environment for verifying the abstract contract."""

    def __init__(self) -> None:
        self._expected = ""
        self._submitted = ""

    def reset(self, task: dict[str, Any]) -> str:
        self._expected = str(task["answer"])
        self._submitted = ""
        return str(task["prompt"])

    def step(self, action: str) -> tuple[str, bool, dict[str, Any]]:
        self._submitted = action
        return "<tool_response>ok</tool_response>", True, {"submitted": action}

    def verify(self) -> float:
        return 1.0 if self._submitted == self._expected else 0.0


def test_cannot_instantiate_abstract_base() -> None:
    """Requirement: AgentEnvironment cannot be instantiated directly."""
    with pytest.raises(TypeError):
        AgentEnvironment()  # type: ignore[abstract]


def test_concrete_subclass_works() -> None:
    """Requirement: Concrete subclass implementing reset, step, verify works properly."""
    env = _DummyEnvironment()
    prompt = env.reset({"prompt": "What is 2+2?", "answer": "4"})
    assert prompt == "What is 2+2?"

    obs, done, info = env.step("4")
    assert obs == "<tool_response>ok</tool_response>"
    assert done is True
    assert info["submitted"] == "4"
    assert env.verify() == 1.0
