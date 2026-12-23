"""TensorBoard experiment logger wrapping ``SummaryWriter``."""

from pathlib import Path

from torch import Tensor
from torch.utils.tensorboard import SummaryWriter


class TensorBoardLogger:
    """Writes scalar metrics and diagnostic figures to TensorBoard event files."""

    def __init__(self, log_dir: str | Path) -> None:
        """Create ``log_dir`` and initialize a TensorBoard ``SummaryWriter``."""
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._writer = SummaryWriter(log_dir=str(self.log_dir))

    def log_scalars(self, step: int, scalars: dict[str, float]) -> None:
        """Write each scalar in ``scalars`` at ``step``."""
        for tag, value in scalars.items():
            self._writer.add_scalar(tag, float(value), global_step=step)

    def log_image(self, tag: str, image: Tensor, step: int) -> None:
        """Write a ``(C, H, W)`` image tensor at ``step``."""
        self._writer.add_image(tag, image, global_step=step)

    def flush(self) -> None:
        """Flush buffered TensorBoard events to disk."""
        self._writer.flush()

    def close(self) -> None:
        """Flush and close the underlying ``SummaryWriter``."""
        self._writer.flush()
        self._writer.close()
