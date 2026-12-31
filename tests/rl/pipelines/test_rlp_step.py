"""Integration tests for RlpStep end-to-end training step."""

import pytest
import torch
import torch.nn as nn

from helion.rl.config.rlp_config import RlpConfig
from helion.rl.pipelines.rlp_step import RlpStep


class _TinyCpuLm(nn.Module):
    """Minimal CPU language model returning {'logits': (B, T, V)}."""

    def __init__(self, vocab_size: int = 32, dim: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.proj = nn.Linear(dim, dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        h = torch.tanh(self.proj(self.embed(input_ids)))
        return {"logits": self.head(h)}


@pytest.mark.parametrize("lambda_ntp", [0.0, 0.1])
def test_rlp_step_end_to_end_updates_params_and_returns_telemetry(
    lambda_ntp: float,
) -> None:
    """RlpStep updates model weights, initializes/updates EMA, and returns telemetry."""
    torch.manual_seed(42)
    vocab_size = 32
    model = _TinyCpuLm(vocab_size=vocab_size, dim=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    cfg = RlpConfig(
        group_size=2,
        num_positions=2,
        position_sampler="uniform",
        max_thought_tokens=4,
        min_thought_tokens=1,
        min_budget_tokens=2,
        lookahead_k=1,
        teacher_mode="ema",
        ema_tau=0.9,
        lambda_ntp=lambda_ntp,
        think_start_id=30,
        think_end_id=31,
        seed=42,
    )
    step = RlpStep(
        config=cfg,
        model=model,
        optimizer=optimizer,
        vocab_size=vocab_size,
        use_kv_cache=False,
    )

    params_before = [p.detach().clone() for p in model.parameters()]
    input_ids = torch.randint(0, 28, (2, 8), dtype=torch.long)

    telemetry = step.run_step(input_ids)

    expected_keys = {
        "rlp_loss",
        "rlp_info_gain_mean",
        "rlp_positive_gain_rate",
        "rlp_thought_len_mean",
        "rlp_truncation_rate",
        "rlp_thought_entropy",
        "rlp_kl",
        "rlp_ntp_loss",
    }
    assert expected_keys.issubset(telemetry.keys())
    for key in expected_keys:
        val = telemetry[key]
        assert isinstance(val, float)
        assert torch.isfinite(torch.tensor(val))

    if lambda_ntp > 0.0:
        assert telemetry["rlp_ntp_loss"] > 0.0
    else:
        assert telemetry["rlp_ntp_loss"] == 0.0

    # At least one parameter must have updated.
    any_changed = any(
        not torch.equal(before, after.detach())
        for before, after in zip(params_before, model.parameters(), strict=True)
    )
    assert any_changed

    # EMA teacher should now be lazily initialized.
    assert step.teacher.teacher_model is not None
