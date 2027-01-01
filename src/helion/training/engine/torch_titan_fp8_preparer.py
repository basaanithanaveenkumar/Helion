"""TorchTitan-style preparation for looped models: dynamic FP8, regional compile, FSDP2."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
from loguru import logger

from helion.training.engine.compile_targets import CompileTargets
from helion.training.engine.torch_titan_fp8_config import TorchTitanFp8Config


class TorchTitanFp8Preparer:
    """Applies dynamic ``torchao`` FP8 -> regional ``torch.compile`` -> ``FSDP2`` in order."""

    @staticmethod
    def should_convert_module(
        module_name: str, module: nn.Module, skip_patterns: list[str]
    ) -> bool:
        """Return True for eligible unconverted ``nn.Linear`` modules not in ``skip_patterns``."""
        is_linear = isinstance(module, nn.Linear)
        is_already_converted = type(module).__name__ in ("Float8Linear", "MXLinear")
        if not is_linear or is_already_converted:
            return False
        low = module_name.lower()
        return not any(pat.lower() in low for pat in skip_patterns)

    @staticmethod
    def _build_fp8_config(recipe: str) -> Any:
        """Build a stateless dynamic ``torchao`` Float8LinearConfig for ``recipe``."""
        try:
            from torchao.float8 import Float8LinearConfig
        except ImportError as exc:
            raise RuntimeError(
                "torch_titan_fp8.enabled=true requires 'torchao' (pip install torchao)."
            ) from exc
        if recipe == "rowwise":
            return Float8LinearConfig.from_recipe_name("rowwise")
        return Float8LinearConfig.from_recipe_name("tensorwise")

    @classmethod
    def _apply_float8_training(
        cls,
        model: nn.Module,
        recipe: str,
        filter_fn: Callable[[nn.Module, str], bool],
        label: str,
        skip_patterns: list[str],
    ) -> nn.Module:
        fp8_cfg = cls._build_fp8_config(recipe)
        from torchao.float8 import convert_to_float8_training

        converted = convert_to_float8_training(model, config=fp8_cfg, module_filter_fn=filter_fn)
        setattr(converted, "_helion_fp8_recipe", recipe)  # noqa: B010
        logger.info("Applied TorchTitan dynamic FP8 (recipe={}) skipping {}", label, skip_patterns)
        return converted

    @classmethod
    def _apply_mxfp8(
        cls,
        model: nn.Module,
        filter_fn: Callable[[nn.Module, str], bool],
    ) -> nn.Module:
        """Validate all CUDA devices and ``torchao`` MXFP8 before mutating ``model``."""
        cuda_devs = {p.device for p in model.parameters() if p.is_cuda}
        for dev in cuda_devs:
            cc = torch.cuda.get_device_capability(dev)
            if cc < (10, 0):
                raise RuntimeError(
                    f"mxfp8 requires Blackwell (SM100+) GPU, got SM{cc[0]}{cc[1]} on {dev}."
                )
        from torchao.prototype.mx_formats import MXLinearConfig
        from torchao.quantization import quantize_

        mx_cfg = MXLinearConfig.from_recipe_name("mxfp8_rceil")
        quantize_(model, mx_cfg, filter_fn=filter_fn)
        setattr(model, "_helion_fp8_recipe", "mxfp8")  # noqa: B010
        return model

    @classmethod
    def _apply_fp8(
        cls,
        model: nn.Module,
        config: TorchTitanFp8Config,
        convert_fn: Callable[..., nn.Module] | None = None,
    ) -> nn.Module:
        """Step 1: Convert eligible ``nn.Linear`` layers using stateless dynamic FP8 scaling."""
        def _filter(mod: nn.Module, fqn: str) -> bool:
            return cls.should_convert_module(fqn, mod, config.skip_module_patterns)

        if convert_fn is not None:
            return convert_fn(model, module_filter_fn=_filter)
        if config.fp8_recipe == "mxfp8":
            try:
                converted = cls._apply_mxfp8(model, _filter)
                logger.info(
                    "Applied TorchTitan MXFP8 (mxfp8_rceil) skipping {}",
                    config.skip_module_patterns,
                )
                return converted
            except (ImportError, AttributeError, ValueError, RuntimeError, TypeError) as exc:
                logger.warning("MXFP8 unavailable ({}); falling back to rowwise FP8.", exc)
                return cls._apply_float8_training(
                    model, "rowwise", _filter, "rowwise fallback", config.skip_module_patterns
                )
        return cls._apply_float8_training(
            model, config.fp8_recipe, _filter, config.fp8_recipe, config.skip_module_patterns
        )

    @staticmethod
    def _is_loop_container(mod: Any) -> bool:
        return isinstance(getattr(mod, "block", None), nn.Module) and hasattr(mod, "max_loops")

    @classmethod
    def _expand_block(
        cls, name: str, mod: nn.Module, is_core: bool
    ) -> list[tuple[str, nn.Module, bool]]:
        if isinstance(mod, nn.ModuleList):
            return [(f"{name}.{i}", child, is_core) for i, child in enumerate(mod)]
        blk = getattr(mod, "block", None)
        if is_core and isinstance(blk, nn.Module):
            return [(f"{name}.block", blk, True)]
        return [(name, mod, is_core)]

    @classmethod
    def _find_block_containers(cls, model: nn.Module) -> list[tuple[str, nn.Module, bool]]:
        """Discover ``(name, module, is_core)`` blocks for regional compile and FSDP2."""
        skip = frozenset(("embed", "embedding", "final_norm", "norm", "lm_head", "mtp_head"))
        order = getattr(model, "exec_order", None)
        has_loop_order = isinstance(order, (list, tuple)) and any(
            cls._is_loop_container(getattr(model, n, None)) for n in order if n not in skip
        )
        if has_loop_order and isinstance(order, (list, tuple)):
            items: list[tuple[str, nn.Module, bool]] = []
            for name in order:
                if name in skip:
                    continue
                mod = getattr(model, name, None)
                if isinstance(mod, nn.Module):
                    is_core = cls._is_loop_container(mod)
                    items.extend(cls._expand_block(name, mod, is_core))
            return items
        targets: list[tuple[str, nn.Module, bool]] = []
        for attr, is_core in (("prelude", False), ("core", True), ("coda", False)):
            block = getattr(model, attr, None)
            if isinstance(block, nn.Module):
                targets.extend(cls._expand_block(attr, block, is_core))
        return targets

    @classmethod
    def _apply_regional_compile(cls, model: nn.Module, config: TorchTitanFp8Config) -> int:
        """Step 2: Compile attention/SwiGLU leaves (FP8 casts fuse; checkpoints never recompile)."""
        if not config.regional_compile:
            return 0
        count = CompileTargets.compile_leaves(model)
        if count == 0:
            for name, block, _ in cls._find_block_containers(model):
                block.compile()
                count += 1
                logger.debug("Enabled regional torch.compile on block '{}'", name)
            logger.info("Enabled regional torch.compile on {} block(s).", count)
        return count

    @classmethod
    def _apply_fsdp2(cls, model: nn.Module, config: TorchTitanFp8Config) -> int:
        """Step 3: Apply ``FSDP2`` with ``reshard_after_forward=False`` on looped ``core``."""
        if not config.use_fsdp2:
            return 0
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            logger.warning("use_fsdp2=true but torch.distributed is not initialized; skipping.")
            return 0
        from torch.distributed.fsdp import fully_shard

        wrapped = 0
        for name, block, is_core in cls._find_block_containers(model):
            reshard = (
                config.core_reshard_after_forward
                if is_core
                else config.non_core_reshard_after_forward
            )
            fully_shard(block, reshard_after_forward=reshard)
            wrapped += 1
            logger.debug("Wrapped '{}' with FSDP2 (reshard={})", name, reshard)
        fully_shard(model)
        logger.info("Applied FSDP2 to {} block(s).", wrapped)
        return wrapped

    @classmethod
    def prepare(
        cls,
        model: nn.Module,
        config: TorchTitanFp8Config,
        convert_fn: Callable[..., nn.Module] | None = None,
    ) -> nn.Module:
        """Run TorchTitan setup order when ``config.enabled`` is True; no-op otherwise."""
        if not config.enabled:
            return model
        model = cls._apply_fp8(model, config, convert_fn=convert_fn)
        cls._apply_regional_compile(model, config)
        cls._apply_fsdp2(model, config)
        return model
