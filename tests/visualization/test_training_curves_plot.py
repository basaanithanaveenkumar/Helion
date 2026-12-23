"""Unit tests for TrainingCurvesPlot visualizer (docs/specs/llm_pretrain.md §5 M4)."""

from pathlib import Path

import pytest

from helion.core.registry import VISUALIZERS
from helion.visualization.training_curves_plot import TrainingCurvesPlot

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def test_training_curves_plot_registry_and_train_plus_val_render(tmp_path: Path) -> None:
    """Requirement: M4 VISUALIZERS — registered as 'training_curves_plot' and writes valid PNG."""
    assert VISUALIZERS.get("training_curves_plot") is TrainingCurvesPlot
    plotter = VISUALIZERS.build({"type": "training_curves_plot"})

    output_path = tmp_path / "figures" / "training_curves.png"
    saved = plotter.render(
        steps=[1, 2, 3, 4],
        train_losses=[4.2, 3.8, 3.5, 3.3],
        output_path=output_path,
        val_steps=[2, 4],
        val_losses=[3.9, 3.4],
        title="Smoke Loss Curves",
    )
    assert saved == output_path
    assert saved.is_file()
    assert saved.read_bytes().startswith(_PNG_SIGNATURE)


def test_training_curves_plot_train_only_and_mismatch_error(tmp_path: Path) -> None:
    """Requirement: M4 TrainingCurvesPlot — renders train-only curves; rejects length mismatch."""
    plotter = TrainingCurvesPlot()
    output_path = tmp_path / "train_only.png"
    saved = plotter.render(steps=[1, 2], train_losses=[3.1, 2.9], output_path=output_path)
    assert saved.is_file()
    assert saved.read_bytes().startswith(_PNG_SIGNATURE)

    with pytest.raises(ValueError):
        plotter.render(steps=[1, 2, 3], train_losses=[3.1], output_path=tmp_path / "bad.png")
