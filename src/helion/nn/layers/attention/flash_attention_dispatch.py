"""Hardware-aware FlashAttention backend selector (FA2 on Ampere, FA4 on Hopper/Blackwell)."""

import importlib
import importlib.util
import inspect
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from loguru import logger
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

_VALID_MODES = ("auto", "fa4", "fa2", "sdpa", "off")


_LOGGED_MESSAGES: set[str] = set()


def _log_once(level: str, message: str) -> None:
    """Emit ``message`` once per process so per-layer backend picks do not flood the log."""
    if message in _LOGGED_MESSAGES:
        return
    _LOGGED_MESSAGES.add(message)
    getattr(logger, level)(message)


def _accepts_kwarg(fn: Callable[..., Any], kwarg: str) -> bool:
    """Return True if ``fn`` accepts ``kwarg`` (or ``**kwargs``)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return kwarg == "dropout_p"
    return kwarg in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _probe_sdpa_gqa() -> bool:
    """Return True if ``F.scaled_dot_product_attention`` accepts ``enable_gqa`` (PyTorch 2.5+)."""
    try:
        t = torch.empty((1, 1, 1, 1), dtype=torch.float32)
        kw: dict[str, Any] = {"enable_gqa": False}
        F.scaled_dot_product_attention(t, t, t, **kw)
        return True
    except TypeError:
        return False


_SDPA_SUPPORTS_GQA: bool = _probe_sdpa_gqa()


class FlashAttentionDispatch:
    """Selects optimal attention kernel by GPU SM capability with logged SDPA fallback."""

    def __init__(
        self,
        device: torch.device | None = None,
        mode: str | bool = "auto",
        layer_name: str = "attention",
    ) -> None:
        """Resolve and log the active backend once for ``device`` and ``mode``."""
        norm_mode = self._normalize_mode(mode)
        self.mode = norm_mode
        self.layer_name = layer_name
        self.backend = self.select_backend(device, mode=norm_mode, layer_name=layer_name)
        self._fa4_module: str | None = None
        self._cached_flash_fn: Callable[..., Any] | None = None
        self._cached_accepts_dropout: bool = True
        self._warned_swa_fallback = False

    @staticmethod
    def _sdpa_flash_available(query: Tensor) -> bool:
        return bool(
            query.is_cuda
            and query.dtype in (torch.bfloat16, torch.float16)
            and torch.cuda.get_device_capability(query.device)[0] >= 8
            and hasattr(torch.backends, "cuda")
            and torch.backends.cuda.flash_sdp_enabled()
        )

    @staticmethod
    def _normalize_mode(mode: str | bool) -> str:
        if isinstance(mode, bool):
            return "auto" if mode else "off"
        key = str(mode).lower()
        if key not in _VALID_MODES:
            raise ValueError(f"flash_attention must be in {_VALID_MODES} or bool, got {mode!r}.")
        return key

    @staticmethod
    def _has_module(name: str) -> bool:
        try:
            spec = importlib.util.find_spec(name)
        except ModuleNotFoundError:
            return False
        if spec is None:
            return False
        try:
            mod: Any = importlib.import_module(name)
            return hasattr(mod, "flash_attn_func")
        except (ImportError, OSError) as exc:
            logger.warning(f"Module '{name}' found but failed to import: {exc}")
            return False

    @classmethod
    def select_backend(
        cls,
        device: torch.device | None = None,
        mode: str = "auto",
        layer_name: str = "attention",
    ) -> str:
        """Return ``'fa4'``, ``'fa2'``, or ``'sdpa'`` and log whether FA was picked or dropped."""
        if mode in ("off", "sdpa"):
            _log_once("info", f"[{layer_name}] FlashAttention disabled (mode={mode}); using SDPA.")
            return "sdpa"
        target = device if device is not None else (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        if target.type != "cuda" or not torch.cuda.is_available():
            _log_once(
                "warning", f"[{layer_name}] FlashAttention dropped (no CUDA device); using SDPA."
            )
            return "sdpa"
        major, minor = torch.cuda.get_device_capability(target)
        has_fa4 = cls._has_module("flash_attn.cute") or cls._has_module("flash_attn_4")
        has_fa2 = cls._has_module("flash_attn")
        if mode in ("auto", "fa4") and major >= 9 and has_fa4:
            _log_once("info", f"[{layer_name}] Picked FlashAttention-4 (SM{major}{minor}).")
            return "fa4"
        if mode in ("auto", "fa2", "fa4") and major >= 8 and has_fa2:
            if mode == "fa4":
                _log_once(
                    "warning", f"[{layer_name}] FA4 unavailable on SM{major}{minor}; using FA2."
                )
            else:
                _log_once("info", f"[{layer_name}] Picked FlashAttention-2 (SM{major}{minor}).")
            return "fa2"
        flash_sdp = bool(
            major >= 8
            and hasattr(torch.backends, "cuda")
            and torch.backends.cuda.flash_sdp_enabled()
        )
        if flash_sdp:
            _log_once("info", 
                f"[{layer_name}] Picked PyTorch SDPA (built-in FlashAttention-2 kernels "
                f"enabled on SM{major}{minor}; fa4={has_fa4}, fa2={has_fa2})."
            )
            return "sdpa"
        _log_once("warning", 
            f"[{layer_name}] FlashAttention dropped on SM{major}{minor} "
            f"(mode={mode}, fa4={has_fa4}, fa2={has_fa2}, flash_sdp={flash_sdp}); "
            f"falling back to SDPA."
        )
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
        mod: Any = importlib.import_module(module_name)
        fn: Callable[..., Any] = mod.flash_attn_func
        q_bthd, k_bthd, v_bthd = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        kw: dict[str, Any] = {"causal": is_causal}
        if fn is not self._cached_flash_fn:
            self._cached_flash_fn = fn
            self._cached_accepts_dropout = _accepts_kwarg(fn, "dropout_p")
        if self._cached_accepts_dropout:
            kw["dropout_p"] = dropout_p
        elif dropout_p > 0.0:
            raise ValueError(
                f"{module_name}.flash_attn_func does not accept dropout_p={dropout_p}."
            )
        if window_size is not None:
            kw["window_size"] = window_size
        res = fn(q_bthd, k_bthd, v_bthd, **kw)
        if isinstance(res, tuple):
            res = res[0]
        return res.transpose(1, 2)  # (B, H, T, d)

    @staticmethod
    def sdpa_attention(
        query: Tensor,
        key: Tensor,
        value: Tensor,
        *,
        attn_mask: Tensor | None = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
    ) -> Tensor:
        """Run PyTorch SDPA using native GQA on PyTorch 2.5+ and repeat fallback on 2.4."""
        use_gqa = query.shape[1] != key.shape[1]
        if use_gqa and not _SDPA_SUPPORTS_GQA:
            group_size = query.shape[1] // key.shape[1]
            key = key.repeat_interleave(group_size, dim=1)  # (B, H, T_kv, d)
            value = value.repeat_interleave(group_size, dim=1)  # (B, H, T_kv, d)
            use_gqa = False
        kw: dict[str, Any] = {
            "attn_mask": attn_mask,
            "dropout_p": dropout_p,
            "is_causal": is_causal,
        }
        if use_gqa:
            kw["enable_gqa"] = True
        return F.scaled_dot_product_attention(query, key, value, **kw)  # (B, H, T, d)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        is_causal: bool = True,
        dropout_p: float = 0.0,
        window_size: int | None = None,
        attn_mask: Tensor | None = None,
    ) -> Tensor:
        """Run attention using the selected hardware backend (B, H, T, d) -> (B, H, T, d)."""
        win = (window_size - 1, 0) if (window_size is not None and is_causal) else None
        if attn_mask is None and query.dtype in (torch.bfloat16, torch.float16):
            if self.backend == "fa4":
                if self._fa4_module is None:
                    self._fa4_module = (
                        "flash_attn.cute" if self._has_module("flash_attn.cute") else "flash_attn_4"
                    )
                return self._call_flash(
                    self._fa4_module, query, key, value, is_causal, dropout_p, win
                )
            if self.backend == "fa2":
                return self._call_flash("flash_attn", query, key, value, is_causal, dropout_p, win)
        if window_size is not None and attn_mask is not None and not self._warned_swa_fallback:
            self._warned_swa_fallback = True
            _log_once(
                "warning",
                f"[{self.layer_name}] SWA (window_size={window_size}) requires standalone "
                f"flash-attn (FA2) or flash-attn-4 (FA4) for native FlashAttention; "
                f"falling back to non-flash SDPA.",
            )
        if attn_mask is None and self.mode != "off" and self._sdpa_flash_available(query):
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                return self.sdpa_attention(
                    query, key, value, attn_mask=None, dropout_p=dropout_p, is_causal=is_causal
                )  # (B, H, T, d)
        return self.sdpa_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal if attn_mask is None else False,
        )  # (B, H, T, d)
