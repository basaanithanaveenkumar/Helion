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
from helion.core.nodes.layer_loop_runner import LayerLoopRunner
from helion.core.ports.port_spec import PortSpec
from helion.core.ports.port_validator import PortValidator
from helion.core.registry import BLOCKS, LAYERS, MODELS
from helion.nn.layers.positional.rotary_embedding import RotaryEmbedding

_RESERVED = {"type", "inputs", "stack", "loop", "loop_mode", "max_loops", "d_cond", "low_rank",
             "elr_model_dim", "entry_shift", "loop1_scale", "repeat", "share_weights",
             "use_gradient_checkpointing", "collect"}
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
        self.exec_order = GraphValidator(self.block_defs).validate(spec, level, node_path)
        self.nodes_cfg, self.outputs_cfg = spec["nodes"], spec.get("outputs", {})
        self.input_ports = tuple(PortSpec(n, tuple(p["shape"]), p["dtype"], bool(p.get("optional", False))) for n, p in spec.get("inputs", {}).items())  # noqa: E501
        self.output_ports = tuple(PortSpec(n, tuple(p["shape"]), p["dtype"], bool(p.get("optional", False))) for n, p in self.outputs_cfg.items())  # noqa: E501
        self._build_children(attach_hooks)

    def _shared_rope(self, type_name: str, kw: dict[str, Any]) -> RotaryEmbedding | None:
        if type_name == "grouped_query_attention" and bool(kw.get("use_rope", False)):
            hdim = int(kw["model_dim"]) // int(kw["num_heads"])
        elif type_name == "multi_head_latent_attention":
            hdim = int(kw["qk_rope_head_dim"])
        else:
            return None
        key = (hdim, int(kw.get("max_seq_len", 2048)), float(kw.get("rope_base", 10000.0)))
        return self.rope_cache.setdefault(key, RotaryEmbedding(*key))

    def _instantiate_one(
        self, cfg: dict[str, Any], child_path: str, attach_hooks: bool
    ) -> nn.Module:
        type_name = str(cfg["type"])
        kwargs = {k: v for k, v in cfg.items() if k not in _RESERVED}
        if type_name in self.block_defs:
            sub_ckpt = bool(cfg.get("use_gradient_checkpointing", self.use_gradient_checkpointing))
            sub_mod = GraphModule(
                self.block_defs[type_name], level="block", node_path=child_path,
                block_defs=self.block_defs, attach_hooks=attach_hooks,
                use_gradient_checkpointing=sub_ckpt,
                checkpoint_every_n_layers=self.checkpoint_every_n_layers,
                rope_cache=self.rope_cache, diagnostics=self.diagnostics,
            )
            if attach_hooks and (sub_mod.input_ports or sub_mod.output_ports):
                PortValidator.attach_hooks(sub_mod, sub_mod.input_ports, sub_mod.output_ports, child_path)  # noqa: E501
            return sub_mod
        for reg in (BLOCKS, LAYERS, MODELS):
            if type_name in reg:
                if type_name == "causal_lm_head":
                    tie = bool(kwargs.pop("tie_embeddings", False))
                    kwargs.pop("logit_softcap", None)
                    if tie and hasattr(self, "embed"):
                        kwargs["tie_weight"] = self.embed.embedding.weight  # type: ignore[union-attr]
                mod = reg.build({"type": type_name, **kwargs})
                if (shared := self._shared_rope(type_name, kwargs)) is not None:
                    mod.rope = shared
                in_p, out_p = getattr(mod, "input_ports", ()), getattr(mod, "output_ports", ())
                if attach_hooks and (in_p or out_p):
                    PortValidator.attach_hooks(mod, tuple(in_p), tuple(out_p), child_path)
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
                self.add_module(name, runner)
                self.max_loops, self.num_loops = runner.max_loops, runner.num_loops
                active_elr = (runner.model_dim, runner.d_cond, runner.low_rank)
                continue
            if cfg.get("loop_mode") == "layer_loop":
                block = self._instantiate_one(cfg, f"{self.node_path}.{name}.block", attach_hooks)
                ll_runner = LayerLoopRunner.from_node_cfg(block, cfg, loop_n)
                self.add_module(name, ll_runner)
                self.max_loops, self.num_loops = ll_runner.max_loops, ll_runner.num_loops
                continue
            if loop_n is not None or repeat <= 1:
                child: nn.Module = self._instantiate_one(cfg, f"{self.node_path}.{name}", attach_hooks)  # noqa: E501
            elif bool(cfg.get("share_weights", False)):
                child = nn.ModuleList([self._instantiate_one(cfg, f"{self.node_path}.{name}", attach_hooks)] * repeat)  # noqa: E501
            else:
                child = nn.ModuleList([self._instantiate_one(cfg, f"{self.node_path}.{name}.{i}", attach_hooks) for i in range(repeat)])  # noqa: E501
            if name == "coda" and active_elr is not None:
                ElrSublayerModulator.attach(child, *active_elr)
            if isinstance(child, GraphModule) and hasattr(child, "max_loops"):
                self.max_loops, self.num_loops = child.max_loops, child.num_loops
            elif isinstance(child, nn.ModuleList):
                for item in child:
                    if isinstance(item, GraphModule) and hasattr(item, "max_loops"):
                        self.max_loops, self.num_loops = item.max_loops, item.num_loops
                        break
            self.add_module(name, child)

    def set_gradient_checkpointing(self, enabled: bool, every_n_layers: int = 1) -> None:
        """Recursively configure activation checkpointing on nested GraphModules."""
        for mod in self.modules():
            if isinstance(mod, GraphModule):
                mod.use_gradient_checkpointing, mod.checkpoint_every_n_layers = bool(enabled), max(1, int(every_n_layers))  # noqa: E501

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
        self, mod: nn.Module, kwargs: dict[str, Any], use_ckpt: bool, cond: Tensor | None = None,
        num_loops: int | None = None,
    ) -> Any:
        if cond is not None and ElrSublayerModulator.is_modulated(mod):
            kwargs = {**kwargs, "cond": cond}
        if num_loops is not None and isinstance(mod, GraphModule) and hasattr(mod, "max_loops"):
            kwargs = {**kwargs, "num_loops": num_loops}
        if use_ckpt and self.training and torch.is_grad_enabled() and kwargs:
            keys, vals = tuple(kwargs.keys()), tuple(kwargs[k] for k in kwargs)
            raw = checkpoint(lambda *vs, m=mod, ks=keys: m(**dict(zip(ks, vs, strict=True))),
                             *vals, use_reentrant=False)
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
                  cond: Tensor | None = None) -> Tensor | None:
        cfg, child = self.nodes_cfg[name], getattr(self, name)
        call_kw = {p: env[r] for p, r in cfg.get("inputs", {}).items()}
        use_ckpt = bool(cfg.get("use_gradient_checkpointing", self.use_gradient_checkpointing))
        if isinstance(child, LayerLoopRunner):
            raw = child(**call_kw, num_loops=num_loops)
            self._store_outputs(name, child, raw, env)
            return cond
        if isinstance(child, ElrLoopRunner):
            raw, elr_cond = child(**call_kw, num_loops=num_loops, return_cond=True)
            self._store_outputs(name, child, raw, env)
            return elr_cond
        if not isinstance(child, nn.ModuleList) and cfg.get("loop") is None:
            self._store_outputs(name, child, self._call_mod(child, call_kw, use_ckpt, cond, num_loops), env)  # noqa: E501
            return cond
        iters = child if isinstance(child, nn.ModuleList) else [child] * int(cfg.get("loop", 0))
        collected: dict[str, list[Tensor]] = {p: [] for p in (cfg.get("collect") or ())}
        for idx, sub in enumerate(iters):
            do_ckpt = use_ckpt and (idx % self.checkpoint_every_n_layers == 0)
            self._store_outputs(name, sub, self._call_mod(sub, call_kw, do_ckpt, cond, num_loops), env)  # noqa: E501
            for port in collected:
                collected[port].append(env[f"{name}.{port}"])
            call_kw = {k: env.get(f"{name}.{k}", v) for k, v in call_kw.items()}
        env.update({f"{name}.{p}": torch.stack(vs, dim=0) for p, vs in collected.items()})
        return cond

    def forward(self, *args: Any, num_loops: int | None = None, cond: Tensor | None = None,
                **inputs: Any) -> dict[str, Any]:
        """Execute validated node graph in topological order and return declared outputs."""
        if self.level == "model":
            self.diagnostics.reset()
        env, elr_cond = self._bind_call_inputs(args, inputs), cond
        if cond is not None and hasattr(self, "elr_modulator"):
            self.elr_modulator.run_graph(self, env, cond, self._call_mod)  # type: ignore[operator]
        else:
            for name in self.exec_order:
                elr_cond = self._run_node(name, env, num_loops=num_loops, cond=elr_cond)
        if self.level == "model":
            self.last_diagnostics = self.diagnostics.to_dict()
        return {n: env[o["from"]] for n, o in self.outputs_cfg.items()}
