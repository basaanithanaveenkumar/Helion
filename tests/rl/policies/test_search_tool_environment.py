"""Unit tests for deterministic SearchToolEnvironment."""

from helion.rl.config.agentic_rl_config import AgenticRlConfig
from helion.rl.policies.search_tool_environment import SearchToolEnvironment

SAMPLE_CORPUS = [
    {"title": "Helion", "text": "Helion is a modular frontier LLM framework built with PyTorch."},
    {"title": "Search-R1", "text": "Search-R1 masks tool_response observation tokens during RL."},
    {"title": "Mars", "text": "Mars is the fourth planet from the Sun in the solar system."},
]


def test_deterministic_tfidf_retrieval_wrapped_in_tool_response() -> None:
    """Requirement: Retrieval wraps top-k snippets in <tool_response>...</tool_response>."""
    cfg = AgenticRlConfig(max_turns=4)
    env = SearchToolEnvironment(corpus=SAMPLE_CORPUS, config=cfg, top_k=1)

    prompt = env.reset({"prompt": "What does Search-R1 mask?", "answer": "observation tokens"})
    assert prompt == "What does Search-R1 mask?"

    query = "<think>Need info.</think><tool_call>Search-R1 observation tokens</tool_call>"
    obs1, done1, _ = env.step(query)
    assert done1 is False
    assert obs1.startswith("<tool_response>")
    assert obs1.endswith("</tool_response>")
    assert "Search-R1" in obs1

    # Deterministic across repeated reset() calls.
    env.reset({"prompt": "What does Search-R1 mask?", "answer": "observation tokens"})
    obs2, done2, _ = env.step(query)
    assert obs2 == obs1
    assert done2 is False


def test_answer_detection_and_normalized_verify() -> None:
    """Requirement: <answer> ends episode; verify() returns 1.0 on match, else 0.0."""
    cfg = AgenticRlConfig(max_turns=4)
    env = SearchToolEnvironment(corpus=SAMPLE_CORPUS, config=cfg, top_k=2)

    env.reset({"prompt": "Fourth planet?", "answer": "Mars"})
    _, done, _ = env.step("<think>I know this.</think><answer>  mars  </answer>")
    assert done is True
    assert env.verify() == 1.0

    env.reset({"prompt": "Fourth planet?", "answer": "Mars"})
    _, done_wrong, _ = env.step("<answer>Jupiter</answer>")
    assert done_wrong is True
    assert env.verify() == 0.0


def test_max_turns_enforcement() -> None:
    """Requirement: Reaching max_turns without an answer ends episode with verify() == 0.0."""
    cfg = AgenticRlConfig(max_turns=2)
    env = SearchToolEnvironment(corpus=SAMPLE_CORPUS, config=cfg, top_k=1)
    env.reset({"prompt": "What is Helion?", "answer": "framework"})

    _, done1, _ = env.step("<tool_call>Helion</tool_call>")
    assert done1 is False

    _, done2, _ = env.step("<tool_call>PyTorch</tool_call>")
    assert done2 is True
    assert env.verify() == 0.0


def test_missing_or_malformed_tags_handled_cleanly() -> None:
    """Requirement: Missing/malformed tags return an observation without crashing."""
    cfg = AgenticRlConfig(max_turns=2)
    env = SearchToolEnvironment(corpus=SAMPLE_CORPUS, config=cfg, top_k=1)
    env.reset({"prompt": "What is Mars?", "answer": "planet"})

    obs1, done1, _ = env.step("just some plain text without tags")
    assert isinstance(obs1, str)
    assert done1 is False

    obs2, done2, _ = env.step("<tool_call>unclosed tag")
    assert isinstance(obs2, str)
    assert done2 is True
    assert env.verify() == 0.0
