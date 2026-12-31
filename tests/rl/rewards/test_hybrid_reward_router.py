"""Unit tests for HybridRewardRouter domain dispatch and format gating."""

import pytest

from helion.rl.config.hybrid_reward_config import HybridRewardConfig
from helion.rl.rewards.hybrid_reward_router import HybridRewardRouter


def test_routes_verifiable_domains() -> None:
    """math, code, and format route to verifiable ORMs with KL=0.0 and binary reward."""
    router = HybridRewardRouter(config=HybridRewardConfig(require_format=True))

    math_res = router.score("math", "2+2?", r"<think>2+2=4</think>\boxed{4}", reference="4")
    assert math_res["is_verifiable"] is True
    assert math_res["recommended_kl_beta"] == 0.0
    assert math_res["format_ok"] is True
    assert math_res["reward"] == 1.0

    code_res = router.score(
        "code",
        "Write add",
        "<think>Simple add.</think>```python\ndef add(a, b): return a + b\n```",
        reference="assert add(1, 2) == 3",
    )
    assert code_res["is_verifiable"] is True
    assert code_res["recommended_kl_beta"] == 0.0
    assert code_res["reward"] in (0.0, 1.0)

    fmt_res = router.score("format", "Format it", r"<think>ok</think>\boxed{7}")
    assert fmt_res["is_verifiable"] is True
    assert fmt_res["recommended_kl_beta"] == 0.0
    assert fmt_res["reward"] == 1.0


def test_format_gate_blocks_unformatted_math() -> None:
    """When require_format=True, correct math missing <think> fails format gate."""
    router = HybridRewardRouter(config=HybridRewardConfig(require_format=True))
    res = router.score("math", "2+2?", r"\boxed{4}", reference="4")
    assert res["is_verifiable"] is True
    assert res["format_ok"] is False
    assert res["reward"] == 0.0


@pytest.mark.parametrize("domain", ["chat", "creative", "safety"])
def test_routes_open_ended_domains(domain: str) -> None:
    """Open-ended domains use continuous rubric reward and open_ended_kl_beta."""
    cfg = HybridRewardConfig(open_ended_kl_beta=0.03)
    router = HybridRewardRouter(config=cfg)
    res = router.score(domain, "Tell me a story.", "Once upon a time, a calm river flowed.")
    assert res["is_verifiable"] is False
    assert res["recommended_kl_beta"] == pytest.approx(0.03)
    assert 0.0 <= res["reward"] <= 1.0
    assert isinstance(res["breakdown"], dict)


def test_unknown_domain_raises_value_error() -> None:
    """Routing an unknown domain raises ValueError."""
    router = HybridRewardRouter()
    with pytest.raises(ValueError):
        router.score("unknown_domain", "prompt", "response")


def test_score_batch_mixed_domains() -> None:
    """score_batch handles mixed verifiable and open-ended items."""
    router = HybridRewardRouter()
    results = router.score_batch(
        [
            {
                "domain": "math",
                "prompt": "1+1?",
                "response": r"<think>1+1=2</think>\boxed{2}",
                "reference": "2",
            },
            {
                "domain": "chat",
                "prompt": "Hello",
                "response": "Hello! How can I help you today?",
            },
        ]
    )
    assert len(results) == 2
    assert results[0]["is_verifiable"] is True
    assert results[0]["reward"] == 1.0
    assert results[1]["is_verifiable"] is False
    assert 0.0 <= results[1]["reward"] <= 1.0
