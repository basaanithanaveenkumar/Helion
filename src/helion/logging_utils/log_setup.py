"""Loguru setup helper persisting all training logs to ``<ckpt_dir>/train.log``."""

import sys
from pathlib import Path

from loguru import logger

from helion.logging_utils.logging_config import LoggingConfig


def configure_logging(
    ckpt_dir: str | Path,
    level: str | None = None,
    config: LoggingConfig | None = None,
) -> Path:
    """Configure loguru console and file sink at ``<ckpt_dir>/<filename>``."""
    cfg = config if config is not None else LoggingConfig()
    active_level = level if level is not None else cfg.level
    out_dir = Path(ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / cfg.filename
    logger.remove()
    fmt = "{time:YYYY-MM-DD HH:mm:ss} | {level:<7} | {message}"
    logger.add(sys.stderr, level=active_level, format=fmt, enqueue=False)
    logger.add(
        str(log_path), level=active_level, format=fmt, mode="a",
        enqueue=False, rotation=cfg.rotation, retention=cfg.retention,
    )
    return log_path
