"""Unit tests for InfoGainReward."""

import pytest
import torch

from helion.rl.rewards.info_gain_reward import InfoGainReward


def test_info_gain_reward_exact_numeric_pre_summed() -> None:
    """Computes r^(i) = (S_pred^(i) - S_ema) - penalty * truncated^(i) for pre-summed inputs."""
    reward_fn = InfoGainReward(truncation_penalty=0.5, lookahead_k=1)
    pred_log_probs = torch.tensor([-1.0, -2.5, -0.5, -3.0], dtype=torch.float32)
    ema_log_probs = torch.tensor(-2.0, dtype=torch.float32)
    truncated = torch.tensor([False, True, False, True], dtype=torch.bool)

    out = reward_fn.compute(
        pred_log_probs=pred_log_probs,
        ema_log_probs=ema_log_probs,
        truncated=truncated,
    )

    expected_keys = {
        "rewards",
        "info_gain",
        "pred_log_prob",
        "ema_log_prob",
        "positive_gain_rate",
    }
    assert expected_keys.issubset(out.keys())

    expected_gain = pred_log_probs - ema_log_probs
    expected_rewards = expected_gain - 0.5 * truncated.float()
    torch.testing.assert_close(out["info_gain"], expected_gain)
    torch.testing.assert_close(out["rewards"], expected_rewards)
    torch.testing.assert_close(out["pred_log_prob"], pred_log_probs)
    torch.testing.assert_close(out["ema_log_prob"], ema_log_probs)
    # Gains are [+1.0, -0.5, +1.5, -1.0] -> 2/4 = 0.5 positive.
    assert float(out["positive_gain_rate"]) == pytest.approx(0.5)


def test_info_gain_reward_multi_token_lookahead() -> None:
    """Supports multi-token inputs pred_log_probs (G, k) and ema_log_probs (k,)."""
    reward_fn = InfoGainReward(truncation_penalty=0.25, lookahead_k=3)
    pred_log_probs = torch.tensor(
        [[-0.5, -0.5, -0.5], [-1.0, -1.0, -1.0]],
        dtype=torch.float32,
    )
    ema_log_probs = torch.tensor([-0.6, -0.6, -0.6], dtype=torch.float32)
    truncated = torch.tensor([False, True], dtype=torch.bool)

    out = reward_fn.compute(
        pred_log_probs=pred_log_probs,
        ema_log_probs=ema_log_probs,
        truncated=truncated,
    )

    expected_pred = pred_log_probs.sum(dim=-1)
    expected_ema = ema_log_probs.sum()
    expected_gain = expected_pred - expected_ema
    expected_rewards = expected_gain - 0.25 * truncated.float()

    torch.testing.assert_close(out["pred_log_prob"], expected_pred)
    torch.testing.assert_close(out["ema_log_prob"], expected_ema)
    torch.testing.assert_close(out["info_gain"], expected_gain)
    torch.testing.assert_close(out["rewards"], expected_rewards)
    assert float(out["positive_gain_rate"]) == pytest.approx(0.5)


def test_info_gain_reward_invalid_inputs_raise_value_error() -> None:
    """Invalid lookahead_k or mismatched shapes raise ValueError."""
    with pytest.raises(ValueError):
        InfoGainReward(truncation_penalty=0.0, lookahead_k=0)

    reward_fn = InfoGainReward(truncation_penalty=0.0, lookahead_k=2)
    with pytest.raises(ValueError):
        reward_fn.compute(
            pred_log_probs=torch.zeros(4, 3),  # k=3 != lookahead_k=2
            ema_log_probs=torch.zeros(2),
            truncated=torch.zeros(4, dtype=torch.bool),
        )
    with pytest.raises(ValueError):
        reward_fn.compute(
            pred_log_probs=torch.zeros(4),
            ema_log_probs=torch.tensor(0.0),
            truncated=torch.zeros(3, dtype=torch.bool),  # G mismatch
        )
