"""Hardware-aware FlashAttention backend selector (FA2 on Ampere, FA4 on Hopper/Blackwell)."""

import importlib.util
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from loguru import logger
from torch import Tensor


class FlashAttentionDispatch:
    """Selects optimal attention kernel by GPU SM capability with safe SDPA fallback."""

    def __init__(self, device: torch.device | None = None) -> None:
        """Detect active backend once for ``device``."""
        self.backend = self.select_backend(device)

    @staticmethod
    def _has_module(name: str) -> bool:
        return importlib.util.find_spec(name) is not None

    @classmethod
    def select_backend(cls, device: torch.device | None = None) -> str:
        """Return ``'fa4'`` (Hopper/Blackwell), ``'fa2'`` (Ampere+), or ``'sdpa'``."""
        target = device if device is not None else (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        if target.type != "cuda" or not torch.cuda.is_available():
            return "sdpa"
        major, _minor = torch.cuda.get_device_capability(target)
        if major >= 9 and cls._has_module("flash_attn_4"):
            return "fa4"
        if major >= 9 and cls._has_module("flash_attn"):
            logger.debug(f"SM{major}x GPU detected without flash_attn_4; falling back to fa2.")
            return "fa2"
        if major >= 8 and cls._has_module("flash_attn"):
            return "fa2"
        return "sdpa"

    def _call_flash(
        self,
        module_name: str,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        is_causal: bool,
        dropout_p: float,
        window_size: tuple[int, int] | None,
    ) -> Tensor:
        mod: Any = __import__(module_name)
        fn: Callable[..., Tensor] = mod.flash_attn_func
        q_bthd = query.transpose(1, 2)  # (B, T, H, d)
        k_bthd = key.transpose(1, 2)  # (B, T, H, d)
        v_bthd = value.transpose(1, 2)  # (B, T, H, d)
        kw: dict[str, Any] = {"dropout_p": dropout_p, "causal": is_causal}
        if window_size is not None:
            kw["window_size"] = window_size
        out = fn(q_bthd, k_bthd, v_bthd, **kw)  # (B, T, H, d)
        return out.transpose(1, 2)  # (B, H, T, d)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        is_causal: bool = True,
        dropout_p: float = 0.0,
        window_size: int | None = None,
    ) -> Tensor:
        """Run attention using the selected hardware backend (B, H, T, d) -> (B, H, T, d)."""
        # Step 1: resolve sliding-window tuple if local window requested.
        win = (window_size - 1, 0) if (window_size is not None and is_causal) else None
        if self.backend == "fa4" and query.dtype in (torch.bfloat16, torch.float16):
            return self._call_flash("flash_attn_4", query, key, value, is_causal, dropout_p, win)
        if self.backend == "fa2" and query.dtype in (torch.bfloat16, torch.float16):
            return self._call_flash("flash_attn", query, key, value, is_causal, dropout_p, win)
        # Step 2: portable PyTorch SDPA fallback (handles fp32, CPU, and custom masks).
        return F.scaled_dot_product_attention(
            query, key, value, dropout_p=dropout_p, is_causal=is_causal
        )  # (B, H, T, d)
