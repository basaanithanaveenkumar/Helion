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


def test_tensorboard_logger_demotes_previous_latest_and_supports_purge_step(
    tmp_path: Path,
) -> None:
    tb1 = TensorBoardLogger(tmp_path / "tb", latest_tag=True)
    tb1.log_scalars(1, {"train/loss": 2.0})
    tb1.close()

    first_files = list((tmp_path / "tb").iterdir())
    assert len(first_files) == 1
    assert "_latest_" in first_files[0].name

    old_name = first_files[0].name.replace("_latest_", "_latest_20250101_000000_")
    first_files[0].rename(first_files[0].with_name(old_name))

    tb2 = TensorBoardLogger(tmp_path / "tb", purge_step=1, latest_tag=True)
    tb2.log_scalars(2, {"train/loss": 1.5})
    tb2.close()

    names = sorted(p.name for p in (tmp_path / "tb").iterdir())
    latest_files = [n for n in names if "_latest_" in n]
    assert len(names) == 2
    assert len(latest_files) == 1
    assert tb2.purge_step == 1
