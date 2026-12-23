"""Single-site entry-point exception logger powered by loguru."""

from collections.abc import Callable
from typing import Any

from loguru import logger

from helion.core.errors.node_error import NodeError


class ExceptionHandler:
    """Runs CLI entry-point callables and logs raised errors once via ``loguru``."""

    @staticmethod
    def run(fn: Callable[[], int], context: str = "helion") -> int:
        """Execute ``fn()``, logging ``NodeError`` and unexpected errors once via loguru."""
        try:
            return int(fn())
        except NodeError as exc:
            # Section 9.6: raise without logging at raise site; entry point logs once.
            logger.error(f"[{context}] {type(exc).__name__}: {exc}")
            return 2
        except FileNotFoundError as exc:
            logger.error(f"[{context}] FileNotFoundError: {exc}")
            return 2
        except (ValueError, RuntimeError, ImportError) as exc:
            logger.error(f"[{context}] {type(exc).__name__}: {exc}")
            return 1
        except Exception as exc:  # noqa: BLE001
            logger.opt(exception=exc).error(f"[{context}] Unexpected error: {exc}")
            return 1

    @staticmethod
    def log_and_format(exc: BaseException, context: str = "helion") -> str:
        """Log ``exc`` once via loguru and return the formatted single-line message."""
        message = f"[{context}] {type(exc).__name__}: {exc}"
        logger.error(message)
        return message

    @staticmethod
    def wrap(context: str) -> Callable[[Callable[..., Any]], Callable[..., int]]:
        """Decorator wrapping a CLI ``main`` function with single-site loguru handling."""

        def _decorator(fn: Callable[..., Any]) -> Callable[..., int]:
            def _wrapped(*args: Any, **kwargs: Any) -> int:
                return ExceptionHandler.run(lambda: int(fn(*args, **kwargs)), context=context)

            return _wrapped

        return _decorator
