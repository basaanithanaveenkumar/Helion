"""TensorBoard histogram watcher for raw gradients, activations, and update ratios."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from helion.logging_utils.tensor_board_logger import TensorBoardLogger

_HOOK_SUFFIXES = ("attn", "self_attn", "mlp", "ffn")
_DEFAULT_MAX_ELEMENTS = 100_000


class HistogramWatcher:
    """Captures pre-clip gradient histograms, activation stats, and parameter update ratios."""

    def __init__(
        self,
        model: nn.Module,
        every_n_steps: int = 500,
        max_elements: int = _DEFAULT_MAX_ELEMENTS,
        max_params: int = 24,
        hook_suffixes: tuple[str, ...] = _HOOK_SUFFIXES,
    ) -> None:
        """Register lightweight forward hooks that only record when ``should_log`` is True."""
        if every_n_steps < 1:
            raise ValueError(f"every_n_steps must be >= 1, got {every_n_steps}.")
        if max_elements < 1:
            raise ValueError(f"max_elements must be >= 1, got {max_elements}.")
        if max_params < 1:
            raise ValueError(f"max_params must be >= 1, got {max_params}.")
        self.every_n_steps = every_n_steps
        self.max_elements = max_elements
        self.max_params = max_params
        self._active = False
        self._acts: dict[str, Tensor] = {}
        self._before: dict[str, Tensor] = {}
        self._scalars: dict[str, float] = {}
        self._hists: dict[str, Tensor] = {}
        self._watched_names = self._select_param_names(model.named_parameters(), max_params)
        self._handles = self._register_hooks(model, hook_suffixes)

    @staticmethod
    def _select_param_names(
        named_params: Iterable[tuple[str, nn.Parameter]], max_params: int
    ) -> set[str]:
        """Keep all params when small, else sample first, middle, last, and looped/core layers."""
        all_names = [name for name, p in named_params if p.requires_grad]
        if len(all_names) <= max_params:
            return set(all_names)
        picked: set[str] = set()
        for name in all_names:
            if "core" in name or "adaptive_delta" in name or "loop" in name:
                if len(picked) < max_params // 2:
                    picked.add(name)
        edge = max(1, (max_params - len(picked)) // 3)
        mid_start = max(0, (len(all_names) - edge) // 2)
        picked.update(all_names[:edge])
        picked.update(all_names[mid_start : mid_start + edge])
        picked.update(all_names[-edge:])
        return picked

    def _register_hooks(
        self, model: nn.Module, suffixes: tuple[str, ...]
    ) -> list[Any]:
        """Attach forward hooks on matching attention/MLP submodules."""
        handles: list[Any] = []
        for name, module in model.named_modules():
            if not name.endswith(suffixes):
                continue

            def _hook(_mod: nn.Module, _inp: Any, out: Any, key: str = name) -> None:
                if not self._active:
                    return
                tensor = out[0] if isinstance(out, tuple) else out
                if isinstance(tensor, dict):
                    tensor = tensor.get("output") or tensor.get("tokens")
                if torch.is_tensor(tensor) and tensor.is_floating_point():
                    self._acts[key] = tensor.detach().float()

            handles.append(module.register_forward_hook(_hook))
        return handles

    def should_log(self, step: int) -> bool:
        """Return True on scheduled histogram steps."""
        return step > 0 and step % self.every_n_steps == 0

    def set_active(self, active: bool) -> None:
        """Toggle activation recording before a forward pass."""
        self._active = active
        if not active:
            self._acts.clear()

    def _subsample(self, flat: Tensor) -> Tensor:
        """Subsample large 1-D finite tensors down to ``max_elements`` on-device."""
        if flat.numel() <= self.max_elements:
            return flat.cpu()
        idx = torch.randint(flat.numel(), (self.max_elements,), device=flat.device)
        return flat[idx].cpu()

    def capture_pre_clip(self, model: nn.Module) -> None:
        """Capture raw pre-clip gradients and weight snapshots for update ratios."""
        self._scalars.clear()
        self._hists.clear()
        self._before.clear()
        for name, param in model.named_parameters():
            if name not in self._watched_names:
                continue
            self._before[name] = param.detach().float().clone()
            if param.grad is None:
                continue
            grad_flat = param.grad.detach().float().flatten()
            is_fin = grad_flat.isfinite()
            bad_count = float((~is_fin).sum().item())
            if bad_count > 0:  # all-zero series are noise; global non_finite_count remains
                self._scalars[f"grad_nonfinite/{name}"] = bad_count
            self._scalars[f"grad_norm/{name}"] = float(param.grad.detach().float().norm().item())
            finite = grad_flat[is_fin]
            if finite.numel() > 0:
                hist_tag = f"gradients/{name.replace('.', '/', 1)}"
                self._hists[hist_tag] = self._subsample(finite)

    def capture_post_step(self, model: nn.Module) -> None:
        """Compute ``update_ratio/{name}`` and activation RMS/max/histograms after step."""
        for name, param in model.named_parameters():
            prev = self._before.get(name)
            if prev is None:
                continue
            delta_norm = float((param.detach().float() - prev).norm().item())
            denom = float(prev.norm().item()) + 1e-12
            self._scalars[f"update_ratio/{name}"] = delta_norm / denom
        self._before.clear()
        for name, act in self._acts.items():
            self._scalars[f"act_rms/{name}"] = float(act.pow(2).mean().sqrt().item())
            self._scalars[f"act_max/{name}"] = float(act.abs().max().item())
            if act.isfinite().all():
                self._hists[f"act_hist/{name}"] = self._subsample(act.flatten())
        self._acts.clear()
        self._active = False

    def flush(self, tb: TensorBoardLogger, step: int) -> None:
        """Write buffered scalars and histograms to TensorBoard and clear buffers."""
        if self._scalars:
            tb.log_scalars(step, self._scalars)
        for tag, tensor in self._hists.items():
            tb.log_histogram(tag, tensor, step)
        self._scalars.clear()
        self._hists.clear()

    def remove_hooks(self) -> None:
        """Detach all registered forward hooks and release buffers."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._acts.clear()
        self._before.clear()
        self._scalars.clear()
        self._hists.clear()
