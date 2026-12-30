"""Process/async-safe active KV cache context shared without inverting layer imports."""

from contextvars import ContextVar, Token
from typing import Any

_ACTIVE_KV_CACHE: ContextVar[Any | None] = ContextVar("helion_active_kv_cache", default=None)


def get_active_kv_cache() -> Any | None:
    """Return the currently bound inference KV cache, or ``None`` if inactive."""
    return _ACTIVE_KV_CACHE.get()


def set_active_kv_cache(cache: Any | None) -> Token[Any | None]:
    """Bind ``cache`` for the current context and return a reset token."""
    return _ACTIVE_KV_CACHE.set(cache)


def reset_active_kv_cache(token: Token[Any | None]) -> None:
    """Restore the previous active KV cache from ``token``."""
    _ACTIVE_KV_CACHE.reset(token)
