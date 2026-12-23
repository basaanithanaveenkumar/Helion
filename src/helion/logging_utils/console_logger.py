"""Structured loguru console logger for training and evaluation scalars."""

from loguru import logger


class ConsoleLogger:
    """Formats and emits scalar metrics to loguru (console + ``train.log``)."""

    def __init__(self, prefix: str = "train") -> None:
        """Configure optional log prefix."""
        self.prefix = prefix

    def log_scalars(self, step: int, scalars: dict[str, float]) -> str:
        """Log ``scalars`` at ``step`` via loguru and return the formatted message."""
        if not scalars:
            return ""
        parts = [f"{key}={val:.6g}" for key, val in sorted(scalars.items())]
        message = f"[{self.prefix}] step={step} | " + " | ".join(parts)
        logger.info(message)
        return message
