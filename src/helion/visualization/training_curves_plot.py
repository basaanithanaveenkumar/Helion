"""Training and validation loss/perplexity curve matplotlib renderer."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from helion.core.registry import VISUALIZERS


@VISUALIZERS.register("training_curves_plot")
class TrainingCurvesPlot:
    """Renders train loss and optional validation loss curves to a PNG figure."""

    def render(
        self,
        steps: list[int],
        train_losses: list[float],
        output_path: str | Path,
        val_steps: list[int] | None = None,
        val_losses: list[float] | None = None,
        title: str = "Training Curves",
    ) -> Path:
        """Render training curves to ``output_path`` and return the saved ``Path``."""
        if not steps or len(steps) != len(train_losses):
            raise ValueError("steps and train_losses must be non-empty and of equal length.")
        if val_steps is not None and val_losses is not None and len(val_steps) != len(val_losses):
            raise ValueError("val_steps and val_losses must have equal length.")
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8.0, 4.5))
        ax.plot(steps, train_losses, label="Train Loss", color="#2563eb", linewidth=1.8)
        if val_steps and val_losses:
            ax.plot(
                val_steps, val_losses, label="Val Loss", color="#dc2626", marker="o", linewidth=1.8
            )
        ax.set_xlabel("Step")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        return out
