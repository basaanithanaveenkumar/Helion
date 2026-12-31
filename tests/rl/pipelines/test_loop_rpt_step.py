"""Unit tests for LoopRptStep."""

import math

import torch
import torch.nn as nn

from helion.rl.config.loop_rpt_config import LoopRptConfig
from helion.rl.pipelines.loop_rpt_step import LoopRptStep

EXPECTED_KEYS = {
    "loop_rpt_loss",
    "loop_rpt_info_gain_mean",
    "loop_rpt_exit_entropy",
    "loop_rpt_exit_kl",
    "loop_rpt_expected_loops",
    "loop_rpt_positive_gain_rate",
}


class _TinyLatentModel(nn.Module):
    """Minimal CPU model producing latents, log-evidence, and optional exit probs."""

    def __init__(self, dim: int = 8, num_loops: int = 3) -> None:
        super().__init__()
        self.encoder = nn.Linear(dim, dim)
        self.scorer = nn.Linear(dim, 1)
        self.exit_head = nn.Linear(dim, num_loops)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def score(
        self, z: torch.Tensor, with_exit: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        log_ev = self.scorer(z).squeeze(-1)
        exit_probs = self.exit_head(z).softmax(dim=-1) if with_exit else None
        return log_ev, exit_probs


def test_loop_rpt_step_with_exit_probs() -> None:
    """Runs a full step with exit_probs, updates params and EMA teacher, returns all 6 keys."""
    torch.manual_seed(0)
    cfg = LoopRptConfig(group_size=4, num_loops=3, noise_std=0.1, ema_tau=0.5, seed=7)
    model = _TinyLatentModel(dim=8, num_loops=3)
    before_params = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    step = LoopRptStep(cfg, model, optimizer)

    x = torch.randn(2, 4, 8)
    metrics = step.run_step(
        get_latent=lambda m: m.encode(x),
        score_latent=lambda m, z: m.score(z, with_exit=True),
        exit_prior_type="uniform",
    )

    assert EXPECTED_KEYS.issubset(metrics.keys())
    for key in EXPECTED_KEYS:
        assert math.isfinite(metrics[key]), f"Non-finite metric {key}: {metrics[key]}"

    # At least one parameter changed after optimizer.step()
    changed = any(
        not torch.equal(p0, p1.detach())
        for p0, p1 in zip(before_params, model.parameters(), strict=True)
    )
    assert changed


def test_loop_rpt_step_without_exit_probs() -> None:
    """Runs cleanly when score_latent returns exit_probs=None."""
    torch.manual_seed(1)
    cfg = LoopRptConfig(group_size=3, num_loops=2, noise_std=0.05, ema_tau=0.9, seed=11)
    model = _TinyLatentModel(dim=6, num_loops=2)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    step = LoopRptStep(cfg, model, optimizer)

    x = torch.randn(2, 3, 6)
    metrics = step.run_step(
        get_latent=lambda m: m.encode(x),
        score_latent=lambda m, z: m.score(z, with_exit=False),
    )

    assert EXPECTED_KEYS.issubset(metrics.keys())
    for key in EXPECTED_KEYS:
        assert math.isfinite(metrics[key]), f"Non-finite metric {key}: {metrics[key]}"
