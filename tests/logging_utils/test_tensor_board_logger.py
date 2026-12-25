"""Unit tests for TensorBoardLogger (docs/specs/llm_pretrain.md §4 & §5 M4)."""

from pathlib import Path

import torch

from helion.logging_utils.tensor_board_logger import TensorBoardLogger


def test_tensor_board_logger_writes_scalars_and_image_events(tmp_path: Path) -> None:
    """Requirement: M4 TensorBoardLogger — writes scalar and image events to disk."""
    tb_dir = tmp_path / "tb_events"
    tb_logger = TensorBoardLogger(tb_dir)
    try:
        tb_logger.log_scalars(step=1, scalars={"train/loss": 3.25, "learning_rate": 1e-3})
        tb_logger.log_tensor_scalars(
            step=2, tensors={"train/bpb": torch.tensor(1.5), "optim/lr": torch.tensor(5e-4)}
        )
        tb_logger.log_tensor_scalars(step=3, tensors={})
        image = torch.zeros((3, 8, 8), dtype=torch.float32)
        image[0, :4, :4] = 1.0
        tb_logger.log_image(tag="diagnostics/attention", image=image, step=1)
        tb_logger.flush()
    finally:
        tb_logger.close()

    assert tb_dir.is_dir()
    event_files = list(tb_dir.glob("events.out.tfevents.*"))
    assert len(event_files) >= 1
    assert all(path.stat().st_size > 0 for path in event_files)
