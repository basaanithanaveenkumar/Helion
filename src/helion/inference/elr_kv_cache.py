"""ELR inference KV cache supporting ``last_loop`` (1x memory) and ``per_loop`` modes."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

import torch
from torch import Tensor

from helion.core.kv_cache_context import reset_active_kv_cache, set_active_kv_cache

CacheMode = Literal["last_loop", "per_loop"]


class ElrKvCache:
    """Manages per-layer attention KV caches across ELR loop iterations at inference.

    In ``last_loop`` mode (Paper §3.4 & §5.3), each recurrent layer shares one cache slot
    across all loops: loop ``i`` reads earlier tokens' final-loop keys/values and overwrites
    the current token's slot, holding attention KV memory at the one-loop level for any ``k``.
    In ``per_loop`` mode, each loop index maintains an independent cache slot.
    """

    def __init__(self, mode: CacheMode = "last_loop") -> None:
        """Initialize empty cache in ``last_loop`` (default) or ``per_loop`` mode."""
        if mode not in ("last_loop", "per_loop"):
            raise ValueError(f"mode must be 'last_loop' or 'per_loop', got {mode!r}.")
        self.mode: CacheMode = mode
        self._seq_len: int = 0
        self._active_loop_idx: int = 0
        self._store: dict[tuple[int, int], tuple[Tensor, Tensor]] = {}
        self._committed_len: dict[tuple[int, int], int] = {}
        self._slot_window: dict[tuple[int, int], int | None] = {}

    @property
    def seq_len(self) -> int:
        """Number of committed tokens stored prior to the active forward step."""
        return self._seq_len

    def set_loop_idx(self, loop_idx: int) -> int:
        """Set active loop index and return the previous value for scoped restore."""
        if loop_idx < 0:
            raise ValueError(f"loop_idx must be >= 0, got {loop_idx}.")
        prev = self._active_loop_idx
        self._active_loop_idx = loop_idx
        return prev

    def update(
        self,
        layer_id: int,
        new_k: Tensor,
        new_v: Tensor,
        window_size: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Append or overwrite ``(new_k, new_v)`` for ``layer_id`` and return full K/V."""
        slot_idx = 0 if self.mode == "last_loop" else self._active_loop_idx
        key = (layer_id, slot_idx)
        committed = self._committed_len.get(key, 0)
        past = self._store.get(key)
        if past is not None and committed > 0:
            prev_k = past[0][:, :, :committed, :]  # (B, H, T_past, d)
            prev_v = past[1][:, :, :committed, :]  # (B, H, T_past, d)
            full_k = torch.cat([prev_k, new_k.detach()], dim=2)  # (B, H, T, d)
            full_v = torch.cat([prev_v, new_v.detach()], dim=2)  # (B, H, T, d)
        else:
            full_k = new_k.detach()  # (B, H, T_q, d)
            full_v = new_v.detach()  # (B, H, T_q, d)
        self._store[key] = (full_k, full_v)
        self._slot_window[key] = window_size
        if window_size is not None and new_k.shape[2] == 1 and full_k.shape[2] > window_size:
            return full_k[:, :, -window_size:, :], full_v[:, :, -window_size:, :]
        return full_k, full_v

    def advance(self, num_tokens: int) -> None:
        """Commit the current forward step's tokens and trim SWA slots to ``window_size``."""
        if num_tokens < 0:
            raise ValueError(f"num_tokens must be >= 0, got {num_tokens}.")
        self._seq_len += num_tokens
        for key, (k_t, v_t) in list(self._store.items()):
            win = self._slot_window.get(key)
            if win is not None and k_t.shape[2] > win:
                k_t = k_t[:, :, -win:, :].contiguous()
                v_t = v_t[:, :, -win:, :].contiguous()
                self._store[key] = (k_t, v_t)
            self._committed_len[key] = k_t.shape[2]

    def _rollback_uncommitted(self) -> None:
        """Drop uncommitted tokens from ``_store`` after a failed ``step()``."""
        for key, (k_t, v_t) in list(self._store.items()):
            committed = self._committed_len.get(key, 0)
            if committed <= 0:
                del self._store[key]
                self._slot_window.pop(key, None)
            elif k_t.shape[2] != committed:
                self._store[key] = (k_t[:, :, :committed, :], v_t[:, :, :committed, :])

    @contextmanager
    def step(self, num_tokens: int) -> Iterator[ElrKvCache]:
        """Activate this cache for one prefill/decode step and commit on clean exit."""
        token = set_active_kv_cache(self)
        try:
            yield self
        except Exception:
            self._rollback_uncommitted()
            reset_active_kv_cache(token)
            raise
        else:
            self.advance(num_tokens)
            reset_active_kv_cache(token)

    def num_slots(self) -> int:
        """Return total number of active ``(layer_id, loop_slot)`` KV tensors stored."""
        return len(self._store)

    def memory_bytes(self) -> int:
        """Return total cached K+V storage in bytes across all active slots."""
        return sum(
            k_t.numel() * k_t.element_size() + v_t.numel() * v_t.element_size()
            for k_t, v_t in self._store.values()
        )

    def fork(self, group_size: int) -> ElrKvCache:
        """Clone cache expanded along batch dim ``B -> B * group_size`` with independent storage.

        Preserves ``mode``, ``_seq_len``, ``_active_loop_idx``, ``_committed_len``, and
        ``_slot_window``. Mutating the returned fork never mutates this parent cache.
        """
        if isinstance(group_size, bool) or not isinstance(group_size, int):
            raise TypeError(
                f"group_size must be an int (not bool), got {type(group_size).__name__}."
            )
        if group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {group_size}.")
        forked = ElrKvCache(mode=self.mode)
        forked._seq_len = self._seq_len
        forked._active_loop_idx = self._active_loop_idx
        forked._committed_len = dict(self._committed_len)
        forked._slot_window = dict(self._slot_window)
        for key, (k_t, v_t) in self._store.items():
            # repeat_interleave + contiguous allocates fresh independent storage.
            fk = k_t.repeat_interleave(group_size, dim=0).contiguous()  # (B*G, H, T, d)
            fv = v_t.repeat_interleave(group_size, dim=0).contiguous()  # (B*G, H, T, d)
            forked._store[key] = (fk, fv)
        return forked

    def reset(self) -> None:
        """Drop all cached K/V tensors and reset sequence position to 0."""
        self._seq_len = 0
        self._active_loop_idx = 0
        self._store.clear()
        self._committed_len.clear()
        self._slot_window.clear()
