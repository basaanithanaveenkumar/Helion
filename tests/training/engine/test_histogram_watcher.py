"""Unit tests for ``HistogramWatcher``."""

from pathlib import Path

import torch
import torch.nn as nn

from helion.logging_utils.tensor_board_logger import TensorBoardLogger
from helion.training.engine.histogram_watcher import HistogramWatcher


class _TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.Linear(8, 8)
        self.mlp = nn.Linear(8, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.relu(self.attn(x)))


def test_captures_pre_clip_grads_activations_and_update_ratios(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = _TinyNet()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    watcher = HistogramWatcher(model, every_n_steps=500, max_elements=16)

    assert not watcher.should_log(499)
    assert watcher.should_log(500)

    # Inactive step records nothing.
    watcher.set_active(False)
    _ = model(torch.randn(2, 8)).sum()
    assert watcher._acts == {}

    # Active step captures pre-clip gradients (including non-finite count), acts, and ratios.
    watcher.set_active(True)
    loss = model(torch.randn(2, 8)).sum()
    loss.backward()
    with torch.no_grad():
        model.attn.bias[0] = float("nan")
        model.attn.bias.grad[0] = float("nan")
    watcher.capture_pre_clip(model)
    assert watcher._scalars["grad_nonfinite/attn.bias"] == 1.0
    assert "gradients/attn/bias" in watcher._hists
    assert watcher._hists["gradients/attn/bias"].numel() <= 16
    assert torch.isfinite(watcher._hists["gradients/attn/bias"]).all()

    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    watcher.capture_post_step(model)
    assert "act_rms/attn" in watcher._scalars
    assert "act_max/mlp" in watcher._scalars
    assert "act_hist/attn" in watcher._hists
    assert "update_ratio/attn.weight" in watcher._scalars

    tb = TensorBoardLogger(tmp_path / "tb", annotate_direction=False)
    watcher.flush(tb, step=500)
    tb.close()
    assert watcher._scalars == {}
    assert watcher._hists == {}
    watcher.remove_hooks()
    assert watcher._handles == []
