"""Bottom-up progressive layer-by-layer scheduler with atomic whole-block granularity."""

import math
import random
from typing import Any, Literal

import torch.nn as nn
from loguru import logger

from helion.core.nodes.elr_loop_runner import ElrLoopRunner
from helion.training.engine.progressive_layer_config import ProgressiveLayerConfig

_EMBED_NAMES = ("embed", "embedding")
_HEAD_NAMES = ("final_norm", "norm", "lm_head", "mtp_head")
_SKIP_NAMES = frozenset(_EMBED_NAMES + _HEAD_NAMES)
_MACRO_NAMES = ("prelude", "core", "coda")
_STACK_NAMES = ("layers", "dense_layers", "moe_layers", "blocks", "decoder_layers")
_Stage = tuple[str, list[nn.Parameter]]


class ProgressiveLayerScheduler:
    """Schedules bottom-up freezing and upper-block sampling over atomic transformer blocks."""

    def __init__(self, model: nn.Module, config: ProgressiveLayerConfig) -> None:
        """Discover ordered atomic stages on ``model`` and initialize scheduler state."""
        self.model = model
        self.config = config
        self.granularity: Literal["macro", "layer"] = self._resolve_granularity()
        self._embed_params, self._head_params = self._discover_embed_and_head()
        self.stages: list[_Stage] = self._discover_stages()
        if not self.stages:
            raise ValueError("ProgressiveLayerScheduler found no trainable block stages on model.")
        self._rng = random.Random(config.seed)
        self.active_idx: int = -1
        self.sampled_upper: list[int] = []
        self.last_sample_bucket: int = -1

    @staticmethod
    def _is_loop(mod: Any) -> bool:
        return isinstance(mod, ElrLoopRunner) or hasattr(mod, "max_loops")

    def _is_looped_model(self) -> bool:
        return self._is_loop(getattr(self.model, "core", None)) or any(
            self._is_loop(m) for m in self.model.children()
        )

    def _resolve_granularity(self) -> Literal["macro", "layer"]:
        if self.config.granularity == "auto":
            return "macro" if self._is_looped_model() else "layer"
        return self.config.granularity

    @staticmethod
    def _unique_params(modules: list[nn.Module]) -> list[nn.Parameter]:
        # dict keyed by id() preserves parameter order while deduplicating tied weights.
        seen: dict[int, nn.Parameter] = {}
        for module in modules:
            for param in module.parameters():
                seen.setdefault(id(param), param)
        return list(seen.values())

    def _discover_embed_and_head(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        embed = [getattr(self.model, n) for n in _EMBED_NAMES if hasattr(self.model, n)]
        head = [getattr(self.model, n) for n in _HEAD_NAMES if hasattr(self.model, n)]
        return self._unique_params(embed), self._unique_params(head)

    def _discover_stages(self) -> list[_Stage]:
        if self.granularity == "macro" and (stages := self._discover_macro_stages()):
            return stages
        return self._discover_layer_stages()

    def _exec_order_has_loop(self) -> list[str] | None:
        order = getattr(self.model, "exec_order", None)
        if not isinstance(order, (list, tuple)):
            return None
        names = [n for n in order if n not in _SKIP_NAMES]
        return names if any(self._is_loop(getattr(self.model, n, None)) for n in names) else None

    def _discover_macro_stages(self) -> list[_Stage]:
        names = self._exec_order_has_loop() or list(_MACRO_NAMES)
        return [
            (n, p)
            for n in names
            if isinstance((m := getattr(self.model, n, None)), nn.Module)
            and (p := self._unique_params([m]))
        ]

    def _expand_names(self, names: list[str] | tuple[str, ...]) -> list[_Stage]:
        stages: list[_Stage] = []
        for name in names:
            module = getattr(self.model, name, None)
            if isinstance(module, nn.Module):
                stages.extend(self._expand_container(name, module))
        return stages

    def _expand_container(self, prefix: str, mod: nn.Module) -> list[_Stage]:
        if isinstance(mod, ElrLoopRunner):
            return self._expand_elr_runner(prefix, mod)
        if isinstance(mod, nn.ModuleList):
            stages: list[_Stage] = []
            for idx, child in enumerate(mod):
                params = self._unique_params([child])
                if params:
                    stages.append((f"{prefix}.{idx}", params))
            return stages
        order = getattr(mod, "exec_order", None)
        if isinstance(order, (list, tuple)):
            stages = []
            for child_name in order:
                named_child = getattr(mod, child_name, None)
                if isinstance(named_child, nn.Module):
                    params = self._unique_params([named_child])
                    if params:
                        stages.append((f"{prefix}.{child_name}", params))
            return stages
        params = self._unique_params([mod])
        return [(prefix, params)] if params else []

    def _expand_elr_runner(self, prefix: str, runner: ElrLoopRunner) -> list[_Stage]:
        layers = self._expand_container(f"{prefix}.block", runner.block)
        cond = self._unique_params(
            [runner.loop_conditioner, runner.entry_modulation, runner.adaptive_delta]
        )
        if not layers:
            return [(f"{prefix}.elr_cond", cond)] if cond else []
        if cond:
            name, first = layers[0]
            seen = {id(p) for p in first}
            layers[0] = (name, first + [p for p in cond if id(p) not in seen])
        return layers

    def _discover_layer_stages(self) -> list[_Stage]:
        names = self._exec_order_has_loop()
        if names is None and any(
            isinstance(getattr(self.model, n, None), nn.Module) for n in _MACRO_NAMES
        ):
            names = list(_MACRO_NAMES)
        if names is not None:
            return self._expand_names(names)
        for name in _STACK_NAMES:
            mod_list = getattr(self.model, name, None)
            if isinstance(mod_list, nn.ModuleList) and len(mod_list) > 0:
                return self._expand_container(name, mod_list)
        order = getattr(self.model, "exec_order", None)
        if not isinstance(order, (list, tuple)):
            return []
        return self._expand_names([n for n in order if n not in _SKIP_NAMES])

    @staticmethod
    def _set_requires_grad(param: nn.Parameter, enabled: bool) -> None:
        if not enabled:
            param.grad = None
        param.requires_grad = enabled

    def _apply_embed_head_policy(self) -> None:
        embed_ptrs = {p.data_ptr() for p in self._embed_params}
        head_ptrs = {p.data_ptr() for p in self._head_params}
        shared_ptrs = embed_ptrs & head_ptrs
        tie_on = not (self.config.freeze_embeddings and self.config.freeze_head)
        for params, freeze in (
            (self._embed_params, self.config.freeze_embeddings),
            (self._head_params, self.config.freeze_head),
        ):
            for param in params:
                is_shared = param.data_ptr() in shared_ptrs
                enabled = tie_on if is_shared else not freeze
                self._set_requires_grad(param, enabled)

    def _sample_upper(self, active_idx: int) -> list[int]:
        upper = list(range(active_idx + 1, len(self.stages)))
        frac = self.config.upper_sample_fraction
        min_k = self.config.min_upper_sampled
        if not upper or (frac == 0.0 and min_k == 0):
            return []
        scaled_k = math.ceil(len(upper) * frac)
        sample_count = min(len(upper), max(min_k, scaled_k))
        return sorted(self._rng.sample(upper, sample_count))

    def apply(self, step: int) -> dict[str, Any]:
        """Update ``requires_grad`` for 1-based ``step`` and return schedule status."""
        if step < 1:
            raise ValueError(f"step must be >= 1, got {step}.")
        active_idx = min((step - 1) // self.config.steps_per_stage, len(self.stages) - 1)
        bucket = (step - 1) // self.config.sample_interval_steps
        changed = active_idx != self.active_idx
        if changed or bucket != self.last_sample_bucket:
            self.active_idx, self.last_sample_bucket = active_idx, bucket
            self.sampled_upper = self._sample_upper(active_idx)
        sampled_set = set(self.sampled_upper)
        self._apply_embed_head_policy()
        for idx, (_, params) in enumerate(self.stages):
            for param in params:
                self._set_requires_grad(param, idx == active_idx or idx in sampled_set)
        active_name = self.stages[active_idx][0]
        sampled_names = [self.stages[i][0] for i in self.sampled_upper]
        frozen_names = [self.stages[i][0] for i in range(active_idx)]
        if changed:
            hdr = f"Progressive step {step}: '{active_name}' ({active_idx + 1}/{len(self.stages)})"
            logger.info(f"{hdr}, frozen={len(frozen_names)}, sampled_upper={sampled_names}")
        return {
            "active_idx": active_idx, "active_stage": active_name,
            "frozen_stages": frozen_names, "sampled_upper_stages": sampled_names,
        }

    def state_dict(self) -> dict[str, Any]:
        """Return serializable scheduler state for checkpoint resume."""
        return {
            "active_idx": self.active_idx, "sampled_upper": list(self.sampled_upper),
            "last_sample_bucket": self.last_sample_bucket, "rng": self._rng.getstate(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore scheduler state from a checkpoint dict."""
        self.active_idx = int(state.get("active_idx", -1))
        self.sampled_upper = [int(i) for i in state.get("sampled_upper", [])]
        self.last_sample_bucket = int(state.get("last_sample_bucket", -1))
        if "rng" in state:
            self._rng.setstate(state["rng"])
