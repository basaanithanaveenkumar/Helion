"""Loguru setup helper persisting all training logs to ``<ckpt_dir>/train.log``."""

import sys
from pathlib import Path

from loguru import logger


def configure_logging(ckpt_dir: str | Path, level: str = "INFO") -> Path:
    """Configure loguru console and file sink at ``<ckpt_dir>/train.log``."""
    out_dir = Path(ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"
    logger.remove()
    fmt = "{time:YYYY-MM-DD HH:mm:ss} | {level:<7} | {message}"
    logger.add(sys.stderr, level=level, format=fmt, enqueue=False)
    logger.add(str(log_path), level=level, format=fmt, mode="a", enqueue=False)
    return log_path
