"""Recursive discovery of atomic transformer decoder blocks and shared ELR heads."""

import torch.nn as nn

from helion.core.nodes.elr_loop_runner import ElrLoopRunner

_EMBED_NAMES = ("embed", "embedding")
_HEAD_NAMES = ("final_norm", "norm", "lm_head", "mtp_head")
_SKIP_NAMES = frozenset(_EMBED_NAMES + _HEAD_NAMES)
_STACK_NAMES = ("layers", "dense_layers", "moe_layers", "blocks", "decoder_layers")
_ELR_HEAD_NAMES = ("loop_conditioner", "entry_modulation", "adaptive_delta")


class DecoderBlockDiscoverer:
    """Finds indivisible decoder blocks (norm/attn/ffn/elr_modulator) and shared heads."""

    @staticmethod
    def unique_params(modules: list[nn.Module]) -> list[nn.Parameter]:
        """Collect unique parameter objects in deterministic traversal order."""
        seen: set[int] = set()
        params: list[nn.Parameter] = []
        for mod in modules:
            for param in mod.parameters():
                if id(param) not in seen:
                    seen.add(id(param))
                    params.append(param)
        return params

    @classmethod
    def discover_embed_and_head(
        cls, model: nn.Module
    ) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Return unique embedding parameters and output-head parameters."""
        embed_mods = [getattr(model, n) for n in _EMBED_NAMES if hasattr(model, n)]
        head_mods = [getattr(model, n) for n in _HEAD_NAMES if hasattr(model, n)]
        return cls.unique_params(embed_mods), cls.unique_params(head_mods)

    @classmethod
    def discover_macro_stages(cls, model: nn.Module) -> list[tuple[str, list[nn.Parameter]]]:
        """Return coarse ``prelude``, ``core``, ``coda`` macro stages when present."""
        out: list[tuple[str, list[nn.Parameter]]] = []
        for name in ("prelude", "core", "coda"):
            mod = getattr(model, name, None)
            if isinstance(mod, nn.Module) and (params := cls.unique_params([mod])):
                out.append((name, params))
        return out

    @staticmethod
    def _is_atomic_decoder_block(mod: nn.Module) -> bool:
        """True when a module owns both attention and FFN/MLP children as one decoder unit."""
        child_names = [name.lower() for name, _ in mod.named_children()]
        has_attn = any("attn" in n for n in child_names)
        has_ffn = any(("ffn" in n) or ("mlp" in n) for n in child_names)
        return has_attn and has_ffn

    @classmethod
    def _ordered_children(cls, mod: nn.Module) -> list[tuple[str, nn.Module]]:
        """Return children in execution order for ``GraphModule``/``ModuleList``/``Module``."""
        if isinstance(mod, nn.ModuleList):
            return [(str(i), child) for i, child in enumerate(mod)]
        exec_order = getattr(mod, "exec_order", None)
        if isinstance(exec_order, (list, tuple)) and exec_order:
            children: list[tuple[str, nn.Module]] = []
            for cname in exec_order:
                child = getattr(mod, cname, None)
                if isinstance(child, nn.Module):
                    children.append((str(cname), child))
            return children
        return list(mod.named_children())

    @classmethod
    def _add_runner_params(
        cls, mod: nn.Module, core_runner_params: list[nn.Parameter], seen_ids: set[int]
    ) -> None:
        for param in cls.unique_params([mod]):
            if id(param) not in seen_ids:
                seen_ids.add(id(param))
                core_runner_params.append(param)

    @classmethod
    def _append_block(
        cls, prefix: str, mod: nn.Module, in_core: bool,
        blocks: list[tuple[str, list[nn.Parameter]]], core_indices: set[int],
    ) -> None:
        params = cls.unique_params([mod])
        if not params:
            return
        if in_core:
            core_indices.add(len(blocks))
        blocks.append((prefix, params))

    @classmethod
    def _walk(
        cls, prefix: str, mod: nn.Module, in_core: bool,
        blocks: list[tuple[str, list[nn.Parameter]]],
        core_indices: set[int], core_runner_params: list[nn.Parameter],
        seen_runner_ids: set[int],
    ) -> None:
        if isinstance(mod, ElrLoopRunner):
            for hname in _ELR_HEAD_NAMES:
                hmod = getattr(mod, hname, None)
                if isinstance(hmod, nn.Module):
                    cls._add_runner_params(hmod, core_runner_params, seen_runner_ids)
            cls._walk(
                f"{prefix}.block", mod.block, True, blocks,
                core_indices, core_runner_params, seen_runner_ids,
            )
            return
        if cls._is_atomic_decoder_block(mod):
            cls._append_block(prefix, mod, in_core, blocks, core_indices)
            return
        children = cls._ordered_children(mod)
        if not children:
            cls._append_block(prefix, mod, in_core, blocks, core_indices)
            return
        for cname, child in children:
            if cname in _ELR_HEAD_NAMES:
                cls._add_runner_params(child, core_runner_params, seen_runner_ids)
                continue
            sub_prefix = f"{prefix}.{cname}" if prefix else cname
            cls._walk(
                sub_prefix, child, in_core, blocks,
                core_indices, core_runner_params, seen_runner_ids,
            )

    @classmethod
    def discover_decoder_blocks(
        cls, model: nn.Module
    ) -> tuple[list[tuple[str, list[nn.Parameter]]], set[int], list[nn.Parameter]]:
        """Recursively find atomic decoder blocks, core indices, and shared ELR runner params."""
        blocks: list[tuple[str, list[nn.Parameter]]] = []
        core_indices: set[int] = set()
        core_runner_params: list[nn.Parameter] = []
        seen_runner_ids: set[int] = set()
        if any(isinstance(getattr(model, n, None), nn.Module) for n in ("prelude", "core", "coda")):
            for name in ("prelude", "core", "coda"):
                mod = getattr(model, name, None)
                if isinstance(mod, nn.Module):
                    cls._walk(
                        name, mod, name == "core", blocks,
                        core_indices, core_runner_params, seen_runner_ids,
                    )
            return blocks, core_indices, core_runner_params
        for name in _STACK_NAMES:
            mod_list = getattr(model, name, None)
            if isinstance(mod_list, nn.ModuleList) and len(mod_list) > 0:
                cls._walk(
                    name, mod_list, False, blocks,
                    core_indices, core_runner_params, seen_runner_ids,
                )
                return blocks, core_indices, core_runner_params
        for cname, child in cls._ordered_children(model):
            if cname not in _SKIP_NAMES:
                cls._walk(
                    cname, child, False, blocks,
                    core_indices, core_runner_params, seen_runner_ids,
                )
        return blocks, core_indices, core_runner_params
