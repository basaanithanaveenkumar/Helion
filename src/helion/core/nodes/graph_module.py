"""PyTorch module executing a validated Section 9 YAML block or model node graph."""

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from helion.core.errors.unexpected_input_error import UnexpectedInputError
from helion.core.errors.unknown_type_error import UnknownTypeError
from helion.core.nodes.elr_loop_runner import ElrLoopRunner
from helion.core.nodes.elr_sublayer_modulator import ElrSublayerModulator
from helion.core.nodes.graph_diagnostics import GraphDiagnostics
from helion.core.nodes.graph_validator import GraphValidator
from helion.core.nodes.segment_checkpointer import SegmentCheckpointer
from helion.core.ports.port_spec import PortSpec
from helion.core.ports.port_validator import PortValidator
from helion.core.registry import BLOCKS, LAYERS, MODELS
from helion.nn.layers.positional.rotary_embedding import RotaryEmbedding

_RESERVED = {"type", "inputs", "stack", "loop", "loop_mode", "max_loops", "d_cond", "low_rank",
             "elr_model_dim", "entry_shift", "loop1_scale", "route_replay", "repeat",
             "share_weights", "use_gradient_checkpointing", "collect"}
_ROPE_CACHE_T = dict[tuple[int, int, float], RotaryEmbedding]


class GraphModule(nn.Module):
    """Builds and runs a Section 9 block/model YAML spec preserving attribute-matched keys."""

    def __init__(
        self, spec: dict[str, Any], level: str = "model", node_path: str = "model",
        block_defs: Mapping[str, dict[str, Any]] | None = None, attach_hooks: bool = True,
        use_gradient_checkpointing: bool = False, checkpoint_every_n_layers: int = 1,
        rope_cache: _ROPE_CACHE_T | None = None, diagnostics: GraphDiagnostics | None = None,
    ) -> None:
        """Validate ``spec``, instantiate child modules in topological order, and attach hooks."""
        super().__init__()
        self.spec, self.level, self.node_path = spec, level, node_path
        self.block_defs = dict(block_defs or {})
        self.use_gradient_checkpointing, self.checkpoint_every_n_layers = use_gradient_checkpointing, checkpoint_every_n_layers  # noqa: E501
        self.rope_cache: _ROPE_CACHE_T = rope_cache if rope_cache is not None else {}
        self.diagnostics = diagnostics if diagnostics is not None else GraphDiagnostics()
        self.last_diagnostics: dict[str, Any] = {}
        self._port_hook_handles: list[Any] = []
        self._ckpt_override: bool | None = None
        self.exec_order = GraphValidator(self.block_defs).validate(spec, level, node_path)
        self.nodes_cfg, self.outputs_cfg = spec["nodes"], spec.get("outputs", {})
        self.input_ports = tuple(PortSpec(n, tuple(p["shape"]), p["dtype"], bool(p.get("optional", False))) for n, p in spec.get("inputs", {}).items())  # noqa: E501
        self.output_ports = tuple(PortSpec(n, tuple(p["shape"]), p["dtype"], bool(p.get("optional", False))) for n, p in self.outputs_cfg.items())  # noqa: E501
        self._build_children(attach_hooks)

    def _shared_rope(self, type_name: str, kw: dict[str, Any]) -> RotaryEmbedding | None:
        if type_name in ("grouped_query_attention", "sliding_window_attention") and bool(kw.get("use_rope", False)):  # noqa: E501
            hdim = int(kw["model_dim"]) // int(kw["num_heads"])
        elif type_name == "multi_head_latent_attention":
            hdim = int(kw["qk_rope_head_dim"])
        elif type_name == "deepseek_mtp_head" and bool(kw.get("use_rope", True)):
            hdim = int(kw["model_dim"]) // int(kw["num_heads"])
        else:
            return None
        key = (hdim, int(kw.get("max_seq_len", 2048)), float(kw.get("rope_base", 10000.0)))
        return self.rope_cache.setdefault(key, RotaryEmbedding(*key))

    def _maybe_attach_hooks(
        self, mod: nn.Module, in_p: tuple[PortSpec, ...], out_p: tuple[PortSpec, ...],
        child_path: str, attach_hooks: bool,
    ) -> None:
        if attach_hooks and (in_p or out_p):
            self._port_hook_handles.extend(PortValidator.attach_hooks(mod, in_p, out_p, child_path))

    def _instantiate_one(
        self, cfg: dict[str, Any], child_path: str, attach_hooks: bool
    ) -> nn.Module:
        type_name = str(cfg["type"])
        kwargs = {k: v for k, v in cfg.items() if k not in _RESERVED}
        if type_name in self.block_defs:
            is_stage = self.level == "block" and self.spec.get("norm_position") is None
            sub_ckpt = (
                False
                if is_stage
                else bool(cfg.get("use_gradient_checkpointing", self.use_gradient_checkpointing))
            )
            sub_mod = GraphModule(
                self.block_defs[type_name], level="block", node_path=child_path,
                block_defs=self.block_defs, attach_hooks=attach_hooks,
                use_gradient_checkpointing=sub_ckpt,
                checkpoint_every_n_layers=self.checkpoint_every_n_layers,
                rope_cache=self.rope_cache, diagnostics=self.diagnostics,
            )
            self._maybe_attach_hooks(sub_mod, sub_mod.input_ports, sub_mod.output_ports, child_path, attach_hooks)  # noqa: E501
            return sub_mod
        for reg in (BLOCKS, LAYERS, MODELS):
            if type_name in reg:
                if type_name == "causal_lm_head":
                    tie = bool(kwargs.pop("tie_embeddings", False))
                    kwargs.pop("logit_softcap", None)
                    if tie and hasattr(self, "embed"):
                        kwargs["tie_weight"] = self.embed.embedding.weight  # type: ignore[union-attr]
                elif type_name == "deepseek_mtp_head":
                    kwargs.update({k: cfg[k] for k in ("share_weights", "d_cond", "low_rank", "entry_shift", "loop1_scale") if k in cfg})  # noqa: E501
                mod = reg.build({"type": type_name, **kwargs})
                if (shared := self._shared_rope(type_name, kwargs)) is not None:
                    if hasattr(mod, "set_rope"):
                        mod.set_rope(shared)
                    else:
                        mod.rope = shared
                in_p = tuple(getattr(mod, "input_ports", ()))
                out_p = tuple(getattr(mod, "output_ports", ()))
                self._maybe_attach_hooks(mod, in_p, out_p, child_path, attach_hooks)
                return mod
        raise UnknownTypeError(f"{child_path}: unknown node type '{type_name}'.")

    def _build_children(self, attach_hooks: bool) -> None:
        active_elr: tuple[int, int, int] | None = None
        for name in self.exec_order:
            cfg = self.nodes_cfg[name]
            loop_n, repeat = cfg.get("loop"), int(cfg.get("stack") or cfg.get("repeat", 1))
            if cfg.get("loop_mode") == "elr":
                block = self._instantiate_one(cfg, f"{self.node_path}.{name}.block", attach_hooks)
                runner = ElrLoopRunner.from_node_cfg(block, cfg, loop_n)
                runner._diagnostics = self.diagnostics
                self.add_module(name, runner)
                self.max_loops, self.num_loops = runner.max_loops, runner.num_loops
                active_elr = (runner.model_dim, runner.d_cond, runner.low_rank)
                continue
            if loop_n is not None or repeat <= 1:
                child: nn.Module = self._instantiate_one(cfg, f"{self.node_path}.{name}", attach_hooks)  # noqa: E501
            elif bool(cfg.get("share_weights", False)):
                child = nn.ModuleList([self._instantiate_one(cfg, f"{self.node_path}.{name}", attach_hooks)] * repeat)  # noqa: E501
            else:
                child = nn.ModuleList([self._instantiate_one(cfg, f"{self.node_path}.{name}.{i}", attach_hooks) for i in range(repeat)])  # noqa: E501
            if name == "coda" and active_elr is not None:
                ElrSublayerModulator.attach(child, *active_elr)
            self.add_module(name, child)

    def set_gradient_checkpointing(self, enabled: bool, every_n_layers: int = 1) -> None:
        """Configure single-level activation checkpointing on stage blocks (or self if flat)."""
        every_n = max(1, int(every_n_layers))
        stages: list[GraphModule] = []
        for mod in self.modules():
            if isinstance(mod, GraphModule):
                mod.use_gradient_checkpointing = False
                mod.checkpoint_every_n_layers = every_n
                mod._ckpt_override = bool(enabled)
                if SegmentCheckpointer.can_checkpoint(mod):
                    stages.append(mod)
        if stages:
            for stage in stages:
                stage.use_gradient_checkpointing = bool(enabled)
        else:
            self.use_gradient_checkpointing = bool(enabled)
        for mod in self.modules():
            if hasattr(mod, "set_mtp_gradient_checkpointing"):
                mod.set_mtp_gradient_checkpointing(bool(enabled))  # type: ignore[operator]

    @property
    def collect_diagnostics(self) -> bool:
        """Whether forward collects fp32 activation and attention diagnostics."""
        return self.diagnostics.collect_diagnostics

    @collect_diagnostics.setter
    def collect_diagnostics(self, enabled: bool) -> None:
        self.diagnostics.collect_diagnostics = bool(enabled)

    def detach_port_hooks(self) -> int:
        """Remove all attached PortValidator forward pre/post hooks across nested graphs."""
        removed = 0
        for mod in self.modules():
            if isinstance(mod, GraphModule) and mod._port_hook_handles:
                for handle in mod._port_hook_handles:
                    handle.remove()
                removed += len(mod._port_hook_handles)
                mod._port_hook_handles.clear()
        return removed

    def update_router_biases(self, expert_loads: list[Tensor], rate: float) -> None:
        """Delegate auxiliary-loss-free router bias updates to nested DeepSeekMoE modules."""
        moe_mods = [m for m in self.modules() if hasattr(m, "update_router_bias")]
        for moe_mod, load in zip(moe_mods, expert_loads, strict=False):
            moe_mod.update_router_bias(load, rate)  # type: ignore[operator]

    def _store_outputs(self, node_name: str, mod: nn.Module, raw: Any, env: dict[str, Any]) -> None:
        out_ports: tuple[PortSpec, ...] = tuple(getattr(mod, "output_ports", ()))
        if isinstance(raw, Tensor):
            env[f"{node_name}.{out_ports[0].name if out_ports else 'output'}"] = raw
        elif isinstance(raw, Mapping) and len(out_ports) == 1 and raw and all(isinstance(k, int) for k in raw):  # noqa: E501
            env[f"{node_name}.{out_ports[0].name}"] = raw
        elif isinstance(raw, Mapping):
            env.update({f"{node_name}.{k}": v for k, v in raw.items()})
        elif isinstance(raw, tuple) and out_ports:
            env.update({f"{node_name}.{p.name}": v for p, v in zip(out_ports, raw, strict=True)})

    def _call_mod(
        self, mod: nn.Module, kwargs: dict[str, Any], use_ckpt: bool, cond: Tensor | None = None
    ) -> Any:
        if cond is not None and ElrSublayerModulator.is_modulated(mod):
            kwargs = {**kwargs, "cond": cond}
        if use_ckpt and self.training and torch.is_grad_enabled() and kwargs:
            keys, vals = tuple(kwargs.keys()), tuple(kwargs[k] for k in kwargs)
            recomputing = [False]

            def _run_ckpt(*vs: Any) -> Any:
                kw = dict(zip(keys, vs, strict=True))
                if recomputing[0]:
                    prev = self.diagnostics.recording
                    self.diagnostics.recording = False
                    try:
                        return mod(**kw)
                    finally:
                        self.diagnostics.recording = prev
                out = mod(**kw)
                recomputing[0] = True
                return out

            raw = checkpoint(_run_ckpt, *vals, use_reentrant=False)
        else:
            raw = mod(**kwargs)
        if not isinstance(mod, GraphModule):
            self.diagnostics.record(raw)
        return raw

    def _bind_call_inputs(self, args: tuple[Any, ...], inputs: dict[str, Any]) -> dict[str, Any]:
        env, input_names = dict(inputs), list(self.spec.get("inputs", {}).keys())
        if len(args) > len(input_names):
            raise UnexpectedInputError(f"{self.node_path}: got {len(args)} positional inputs, expected <= {len(input_names)}.")  # noqa: E501
        for name, val in zip(input_names, args, strict=False):
            if name in env:
                raise UnexpectedInputError(f"{self.node_path}, input '{name}': passed twice.")
            env[name] = val
        return env

    def _run_node(self, name: str, env: dict[str, Any], num_loops: int | None = None,
                  cond: Tensor | None = None, allow_ckpt: bool = True) -> Tensor | None:
        cfg, child = self.nodes_cfg[name], getattr(self, name)
        call_kw = {p: env[r] for p, r in cfg.get("inputs", {}).items()}
        if self._ckpt_override is not None:
            use_ckpt = allow_ckpt and self.use_gradient_checkpointing
        else:
            child_handles = (
                isinstance(child, GraphModule)
                and child.use_gradient_checkpointing
                and SegmentCheckpointer.can_checkpoint(child)
            )
            use_ckpt = (
                allow_ckpt
                and bool(cfg.get("use_gradient_checkpointing", self.use_gradient_checkpointing))
                and not child_handles
            )
        if isinstance(child, ElrLoopRunner):
            raw, elr_cond = child(**call_kw, num_loops=num_loops, return_cond=True)
            self._store_outputs(name, child, raw, env)
            return elr_cond
        if not isinstance(child, nn.ModuleList) and cfg.get("loop") is None:
            self._store_outputs(name, child, self._call_mod(child, call_kw, use_ckpt, cond), env)
            return cond
        iters = child if isinstance(child, nn.ModuleList) else [child] * int(cfg.get("loop", 0))
        collected: dict[str, list[Tensor]] = {p: [] for p in (cfg.get("collect") or ())}
        for idx, sub in enumerate(iters):
            do_ckpt = use_ckpt and (idx % self.checkpoint_every_n_layers == 0)
            self._store_outputs(name, sub, self._call_mod(sub, call_kw, do_ckpt, cond), env)
            for port in collected:
                collected[port].append(env[f"{name}.{port}"])
            call_kw = {k: env.get(f"{name}.{k}", v) for k, v in call_kw.items()}
        env.update({f"{name}.{p}": torch.stack(vs, dim=0) for p, vs in collected.items()})
        return cond

    def forward(self, *args: Any, num_loops: int | None = None, cond: Tensor | None = None,
                return_hidden: bool = False, skip_segment_ckpt: bool = False,
                **inputs: Any) -> dict[str, Any]:
        """Execute validated node graph in topological order and return declared outputs."""
        if self.level == "model":
            self.diagnostics.reset()
        env, elr_cond = self._bind_call_inputs(args, inputs), cond
        skip_lm_head = (
            return_hidden and self.level == "model" and bool(self.exec_order)
            and self.exec_order[-1] == "lm_head" and hasattr(self, "lm_head")
        )
        if skip_lm_head:
            for name in self.exec_order[:-1]:
                elr_cond = self._run_node(name, env, num_loops=num_loops, cond=elr_cond)
            lm_in = self.nodes_cfg["lm_head"]["inputs"]
            hidden = env[lm_in.get("hidden_states", next(iter(lm_in.values())))]
            fnorm = getattr(self.lm_head, "final_norm", None)
            if fnorm is not None:
                hidden = fnorm(hidden)
            mtp_mod = getattr(self, "deepseek_mtp", None)
            if mtp_mod is not None and getattr(mtp_mod, "last_expert_loads", None):
                self.diagnostics.expert_load.extend(mtp_mod.last_expert_loads)
            self.last_diagnostics = self.diagnostics.to_dict()
            out = {n: env[o["from"]] for n, o in self.outputs_cfg.items() if o["from"] in env}
            if mtp_mod is not None and getattr(mtp_mod, "last_aux_loss", None) is not None:
                out["mtp_aux_loss"] = mtp_mod.last_aux_loss
            out["hidden_states"] = hidden
            return out
        if cond is not None and hasattr(self, "elr_modulator"):
            self.elr_modulator.run_graph(self, env, cond, self._call_mod)  # type: ignore[operator, union-attr]  # noqa: E501
        elif (
            self.use_gradient_checkpointing
            and not skip_segment_ckpt
            and self.training
            and torch.is_grad_enabled()
            and SegmentCheckpointer.can_checkpoint(self)
        ):
            SegmentCheckpointer.run(self, env, elr_cond, self.checkpoint_every_n_layers)
        else:
            for name in self.exec_order:
                elr_cond = self._run_node(
                    name, env, num_loops=num_loops, cond=elr_cond,
                    allow_ckpt=not skip_segment_ckpt,
                )
        if self.level == "model":
            mtp_mod = getattr(self, "deepseek_mtp", None)
            if mtp_mod is not None and getattr(mtp_mod, "last_expert_loads", None):
                self.diagnostics.expert_load.extend(mtp_mod.last_expert_loads)
            self.last_diagnostics = self.diagnostics.to_dict()
        out = {n: env[o["from"]] for n, o in self.outputs_cfg.items()}
        if self.level == "model":
            mtp_mod = getattr(self, "deepseek_mtp", None)
            if mtp_mod is not None and getattr(mtp_mod, "last_aux_loss", None) is not None:
                out["mtp_aux_loss"] = mtp_mod.last_aux_loss
        return out
