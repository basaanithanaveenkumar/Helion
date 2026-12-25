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
from helion.core.nodes.graph_diagnostics import GraphDiagnostics
from helion.core.nodes.graph_validator import GraphValidator
from helion.core.ports.port_spec import PortSpec
from helion.core.ports.port_validator import PortValidator
from helion.core.registry import BLOCKS, LAYERS, MODELS
from helion.nn.layers.positional.rotary_embedding import RotaryEmbedding

_RESERVED = {"type", "inputs", "stack", "loop", "loop_mode", "max_loops", "d_cond",
             "elr_model_dim", "repeat", "share_weights", "use_gradient_checkpointing", "collect"}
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
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.checkpoint_every_n_layers = checkpoint_every_n_layers
        self.rope_cache: _ROPE_CACHE_T = rope_cache if rope_cache is not None else {}
        self.diagnostics = diagnostics if diagnostics is not None else GraphDiagnostics()
        self.last_diagnostics: dict[str, Any] = {}
        self.exec_order = GraphValidator(self.block_defs).validate(spec, level, node_path)
        self.nodes_cfg: dict[str, dict[str, Any]] = spec["nodes"]
        self.outputs_cfg: dict[str, dict[str, Any]] = spec.get("outputs", {})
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
        if key not in self.rope_cache:
            self.rope_cache[key] = RotaryEmbedding(*key)
        return self.rope_cache[key]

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
        for name in self.exec_order:
            cfg, stack_n, loop_n = self.nodes_cfg[name], self.nodes_cfg[name].get("stack"), self.nodes_cfg[name].get("loop")  # noqa: E501
            repeat = int(stack_n or cfg.get("repeat", 1))
            if cfg.get("loop_mode") == "elr":
                block = self._instantiate_one(cfg, f"{self.node_path}.{name}.block", attach_hooks)
                runner = ElrLoopRunner.from_node_cfg(block, cfg, loop_n)
                self.add_module(name, runner)
                self.max_loops, self.num_loops = runner.max_loops, runner.num_loops
            elif loop_n is not None or repeat <= 1:
                self.add_module(name, self._instantiate_one(cfg, f"{self.node_path}.{name}", attach_hooks))  # noqa: E501
            elif bool(cfg.get("share_weights", False)):
                shared = self._instantiate_one(cfg, f"{self.node_path}.{name}", attach_hooks)
                self.add_module(name, nn.ModuleList([shared for _ in range(repeat)]))
            else:
                self.add_module(name, nn.ModuleList([self._instantiate_one(cfg, f"{self.node_path}.{name}.{i}", attach_hooks) for i in range(repeat)]))  # noqa: E501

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

    def _resolve_val(self, ref: str, env: dict[str, Any]) -> Any:
        return env[ref]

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

    def _call_mod(self, mod: nn.Module, kwargs: dict[str, Any], use_ckpt: bool) -> Any:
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
        env: dict[str, Any] = dict(inputs)
        if not args:
            return env
        input_names = list(self.spec.get("inputs", {}).keys())
        if len(args) > len(input_names):
            raise UnexpectedInputError(f"{self.node_path}: got {len(args)} positional inputs, expected <= {len(input_names)}.")  # noqa: E501
        for name, val in zip(input_names, args, strict=False):
            if name in env:
                raise UnexpectedInputError(f"{self.node_path}, input '{name}': passed twice.")
            env[name] = val
        return env

    def _run_node(self, name: str, env: dict[str, Any], num_loops: int | None = None) -> None:
        cfg, child = self.nodes_cfg[name], getattr(self, name)
        call_kw = {p: self._resolve_val(r, env) for p, r in cfg.get("inputs", {}).items()}
        use_ckpt = bool(cfg.get("use_gradient_checkpointing", self.use_gradient_checkpointing))
        if isinstance(child, ElrLoopRunner):
            self._store_outputs(name, child, child(**call_kw, num_loops=num_loops), env)
        elif isinstance(child, nn.ModuleList) or cfg.get("loop") is not None:
            loop_n = int(cfg.get("loop", 0))
            iters = child if isinstance(child, nn.ModuleList) else [child] * loop_n
            collect_ports = list(cfg.get("collect", []) or [])
            collected: dict[str, list[Tensor]] = {p: [] for p in collect_ports}
            for idx, sub in enumerate(iters):
                do_ckpt = use_ckpt and (idx % self.checkpoint_every_n_layers == 0)
                raw = self._call_mod(sub, call_kw, do_ckpt)
                self._store_outputs(name, sub, raw, env)
                for port in collect_ports:
                    collected[port].append(env[f"{name}.{port}"])
                call_kw = {k: env.get(f"{name}.{k}", v) for k, v in call_kw.items()}
            for port, vals in collected.items():
                env[f"{name}.{port}"] = torch.stack(vals, dim=0)
        else:
            raw = self._call_mod(child, call_kw, use_ckpt)
            self._store_outputs(name, child, raw, env)

    def forward(self, *args: Any, num_loops: int | None = None, **inputs: Any) -> dict[str, Any]:
        """Execute validated node graph in topological order and return declared outputs."""
        if self.level == "model":
            self.diagnostics.reset()
        env = self._bind_call_inputs(args, inputs)
        for name in self.exec_order:
            self._run_node(name, env, num_loops=num_loops)
        if self.level == "model":
            self.last_diagnostics = self.diagnostics.to_dict()
        return {n: self._resolve_val(o["from"], env) for n, o in self.outputs_cfg.items()}
