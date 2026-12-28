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
_STACK_NAMES = ("layers", "dense_layers", "moe_layers", "blocks", "decoder_layers")


class ProgressiveLayerScheduler:
    """Schedules bottom-up freezing and upper-block sampling over atomic transformer blocks."""

    def __init__(self, model: nn.Module, config: ProgressiveLayerConfig) -> None:
        """Discover ordered atomic stages on ``model`` and initialize scheduler state."""
        self.model = model
        self.config = config
        self.granularity: Literal["macro", "layer"] = self._resolve_granularity()
        self._embed_params, self._head_params = self._discover_embed_and_head()
        self.stages: list[tuple[str, list[nn.Parameter]]] = self._discover_stages()
        if not self.stages:
            raise ValueError("ProgressiveLayerScheduler found no trainable block stages on model.")
        self._rng = random.Random(config.seed)
        self.active_idx: int = -1
        self.sampled_upper: list[int] = []
        self.last_sample_bucket: int = -1

    def _is_looped_model(self) -> bool:
        core = getattr(self.model, "core", None)
        return isinstance(core, ElrLoopRunner) or hasattr(core, "max_loops")

    def _resolve_granularity(self) -> Literal["macro", "layer"]:
        if self.config.granularity == "auto":
            return "macro" if self._is_looped_model() else "layer"
        return self.config.granularity

    @staticmethod
    def _unique_params(modules: list[nn.Module]) -> list[nn.Parameter]:
        seen: set[int] = set()
        params: list[nn.Parameter] = []
        for mod in modules:
            for param in mod.parameters():
                if id(param) not in seen:
                    seen.add(id(param))
                    params.append(param)
        return params

    def _discover_embed_and_head(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        embed_mods = [getattr(self.model, n) for n in _EMBED_NAMES if hasattr(self.model, n)]
        head_mods = [getattr(self.model, n) for n in _HEAD_NAMES if hasattr(self.model, n)]
        return self._unique_params(embed_mods), self._unique_params(head_mods)

    def _discover_stages(self) -> list[tuple[str, list[nn.Parameter]]]:
        if self.granularity == "macro":
            stages = self._discover_macro_stages()
            if stages:
                return stages
        return self._discover_layer_stages()

    def _discover_macro_stages(self) -> list[tuple[str, list[nn.Parameter]]]:
        out: list[tuple[str, list[nn.Parameter]]] = []
        for name in ("prelude", "core", "coda"):
            mod = getattr(self.model, name, None)
            if isinstance(mod, nn.Module) and (params := self._unique_params([mod])):
                out.append((name, params))
        return out

    def _expand_container(
        self, prefix: str, mod: nn.Module
    ) -> list[tuple[str, list[nn.Parameter]]]:
        if isinstance(mod, ElrLoopRunner):
            return self._expand_elr_runner(prefix, mod)
        if isinstance(mod, nn.ModuleList):
            pairs = ((f"{prefix}.{i}", self._unique_params([c])) for i, c in enumerate(mod))
            return [(n, p) for n, p in pairs if p]
        if hasattr(mod, "exec_order") and isinstance(mod.exec_order, (list, tuple)):
            out: list[tuple[str, list[nn.Parameter]]] = []
            for cname in mod.exec_order:
                child = getattr(mod, cname, None)
                if isinstance(child, nn.Module) and (params := self._unique_params([child])):
                    out.append((f"{prefix}.{cname}", params))
            return out
        params = self._unique_params([mod])
        return [(prefix, params)] if params else []

    def _expand_elr_runner(
        self, prefix: str, runner: ElrLoopRunner
    ) -> list[tuple[str, list[nn.Parameter]]]:
        layers = self._expand_container(f"{prefix}.block", runner.block)
        cond_mods = [runner.loop_conditioner, runner.entry_modulation, runner.adaptive_delta]
        cond_params = self._unique_params(cond_mods)
        if not layers:
            return [(f"{prefix}.elr_cond", cond_params)] if cond_params else []
        if cond_params:
            first_name, first_params = layers[0]
            seen = {id(p) for p in first_params}
            merged = first_params + [p for p in cond_params if id(p) not in seen]
            layers[0] = (first_name, merged)
        return layers

    def _discover_layer_stages(self) -> list[tuple[str, list[nn.Parameter]]]:
        macro = ("prelude", "core", "coda")
        if any(isinstance(getattr(self.model, n, None), nn.Module) for n in macro):
            mods = ((n, getattr(self.model, n, None)) for n in macro)
            return [s for n, m in mods if isinstance(m, nn.Module) for s in self._expand_container(n, m)]  # noqa: E501
        for name in _STACK_NAMES:
            mod_list = getattr(self.model, name, None)
            if isinstance(mod_list, nn.ModuleList) and len(mod_list) > 0:
                return self._expand_container(name, mod_list)
        if hasattr(self.model, "exec_order") and isinstance(self.model.exec_order, (list, tuple)):
            mods = ((n, getattr(self.model, n, None)) for n in self.model.exec_order if n not in _SKIP_NAMES)  # noqa: E501
            return [s for n, m in mods if isinstance(m, nn.Module) for s in self._expand_container(n, m)]  # noqa: E501
        return []

    @staticmethod
    def _set_requires_grad(param: nn.Parameter, enabled: bool) -> None:
        if not enabled:
            param.grad = None
        param.requires_grad = enabled

    def _apply_embed_head_policy(self) -> None:
        shared = {p.data_ptr() for p in self._embed_params} & {
            p.data_ptr() for p in self._head_params
        }
        tie_on = not (self.config.freeze_embeddings and self.config.freeze_head)
        for params, freeze in (
            (self._embed_params, self.config.freeze_embeddings),
            (self._head_params, self.config.freeze_head),
        ):
            for param in params:
                self._set_requires_grad(param, tie_on if param.data_ptr() in shared else not freeze)

    def _sample_upper(self, active_idx: int) -> list[int]:
        upper = list(range(active_idx + 1, len(self.stages)))
        if not upper:
            return []
        if self.config.upper_sample_fraction == 0.0 and self.config.min_upper_sampled == 0:
            return []
        raw_k = math.ceil(len(upper) * self.config.upper_sample_fraction)
        k = min(len(upper), max(self.config.min_upper_sampled, raw_k))
        return sorted(self._rng.sample(upper, k))

    def apply(self, step: int) -> dict[str, Any]:
        """Update ``requires_grad`` for 1-based ``step`` and return schedule status."""
        if step < 1:
            raise ValueError(f"step must be >= 1, got {step}.")
        active_idx = min((step - 1) // self.config.steps_per_stage, len(self.stages) - 1)
        bucket = (step - 1) // self.config.sample_interval_steps
        stage_changed = active_idx != self.active_idx
        if stage_changed or bucket != self.last_sample_bucket:
            self.active_idx = active_idx
            self.last_sample_bucket = bucket
            self.sampled_upper = self._sample_upper(active_idx)
        sampled_set = set(self.sampled_upper)
        self._apply_embed_head_policy()
        for idx, (_, params) in enumerate(self.stages):
            trainable = idx == active_idx or idx in sampled_set
            for param in params:
                self._set_requires_grad(param, trainable)
        active_name = self.stages[active_idx][0]
        sampled_names = [self.stages[i][0] for i in self.sampled_upper]
        frozen_names = [self.stages[i][0] for i in range(active_idx)]
        if stage_changed:
            logger.info(
                f"Progressive stage transition at step {step}: active='{active_name}' "
                f"({active_idx + 1}/{len(self.stages)}), frozen={len(frozen_names)}, "
                f"sampled_upper={sampled_names}"
            )
        return {
            "active_idx": active_idx, "active_stage": active_name,
            "frozen_stages": frozen_names, "sampled_upper_stages": sampled_names,
        }

    def state_dict(self) -> dict[str, Any]:
        """Return serializable scheduler state for checkpoint resume."""
        return {
            "active_idx": self.active_idx,
            "sampled_upper": list(self.sampled_upper),
            "last_sample_bucket": self.last_sample_bucket,
            "rng": self._rng.getstate(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore scheduler state from a checkpoint dict."""
        self.active_idx = int(state.get("active_idx", -1))
        self.sampled_upper = [int(i) for i in state.get("sampled_upper", [])]
        self.last_sample_bucket = int(state.get("last_sample_bucket", -1))
        if "rng" in state:
            self._rng.setstate(state["rng"])
