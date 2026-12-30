"""Attaches and executes ``LoopConditionedSublayer`` wrappers on pre-norm GraphModule blocks."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch.nn as nn
from torch import Tensor

from helion.nn.layers.looping.loop_conditioned_sublayer import LoopConditionedSublayer


class ElrSublayerModulator(nn.Module):
    """Wraps every pre-norm ``(norm, op, add)`` triple with a ``LoopConditionedSublayer``."""

    def __init__(
        self,
        triples: Mapping[str, tuple[str, str]],
        model_dim: int,
        d_cond: int,
        low_rank: int = 256,
    ) -> None:
        """Create one ``LoopConditionedSublayer`` per ``(norm, op, res)`` triple."""
        super().__init__()
        self.triples: dict[str, tuple[str, str]] = dict(triples)
        self.sublayers = nn.ModuleDict(
            {
                op_name: LoopConditionedSublayer(model_dim, d_cond=d_cond, rank=low_rank)
                for op_name, _ in self.triples.values()
            }
        )

    @staticmethod
    def find_triples(
        exec_order: Sequence[str], nodes_cfg: Mapping[str, Mapping[str, Any]]
    ) -> dict[str, tuple[str, str]]:
        """Identify consecutive pre-norm ``(norm, op, add)`` triples in ``exec_order``."""
        triples: dict[str, tuple[str, str]] = {}
        idx = 0
        while idx + 2 < len(exec_order):
            norm_name, op_name, res_name = exec_order[idx], exec_order[idx + 1], exec_order[idx + 2]
            norm_in = nodes_cfg[norm_name].get("inputs", {})
            op_in = nodes_cfg[op_name].get("inputs", {})
            res_cfg = nodes_cfg[res_name]
            res_in = res_cfg.get("inputs", {})
            if (
                res_cfg.get("type") == "add"
                and op_in.get("tokens") == f"{norm_name}.output"
                and res_in.get("right") == f"{op_name}.output"
                and res_in.get("left") == norm_in.get("tokens")
            ):
                triples[norm_name] = (op_name, res_name)
                idx += 3
                continue
            idx += 1
        return triples

    @classmethod
    def attach(
        cls, module: nn.Module, model_dim: int, d_cond: int, low_rank: int = 256
    ) -> int:
        """Recursively attach modulators to pre-norm ``transformer_layer`` GraphModules."""
        if isinstance(module, nn.ModuleList):
            return sum(cls.attach(child, model_dim, d_cond, low_rank) for child in module)
        if not hasattr(module, "exec_order") or not hasattr(module, "nodes_cfg"):
            return 0
        spec = getattr(module, "spec", {})
        if spec.get("norm_position") == "pre":
            triples = cls.find_triples(module.exec_order, module.nodes_cfg)
            if triples:
                mod = cls(triples, model_dim, d_cond, low_rank)
                module.add_module("elr_modulator", mod)
                return len(triples)
        total = 0
        for name in module.exec_order:
            total += cls.attach(getattr(module, name), model_dim, d_cond, low_rank)
        return total

    @classmethod
    def is_modulated(cls, module: nn.Module) -> bool:
        """Return True when ``module`` or any descendant GraphModule carries a modulator."""
        if isinstance(module, nn.ModuleList):
            return any(cls.is_modulated(child) for child in module)
        if hasattr(module, "elr_modulator"):
            return True
        if not hasattr(module, "exec_order"):
            return False
        return any(cls.is_modulated(getattr(module, name)) for name in module.exec_order)

    def run_triple(
        self,
        op_name: str,
        residual: Tensor,
        cond: Tensor,
        norm_mod: nn.Module,
        op_fn: Callable[[Tensor], Any],
        primary_out: str = "output",
    ) -> tuple[Tensor, Any]:
        """Run one pre-norm triple via ``LoopConditionedSublayer`` preserving aux outputs."""
        captured: dict[str, Any] = {}

        def _bare(hidden: Tensor) -> Tensor:
            raw = op_fn(hidden)
            captured["raw"] = raw
            if isinstance(raw, Mapping):
                return raw[primary_out]
            if isinstance(raw, tuple):
                return raw[0]
            return raw

        sublayer: LoopConditionedSublayer = self.sublayers[op_name]  # type: ignore[assignment]
        out = sublayer(residual, cond, norm_mod, _bare)  # (B, T, D)
        return out, captured["raw"]

    def run_graph(
        self, graph: nn.Module, env: dict[str, Any], cond: Tensor, call_mod: Callable[..., Any]
    ) -> None:
        """Execute a pre-norm ``GraphModule`` applying ``LoopConditionedSublayer`` per triple."""
        skip: set[str] = set()
        for name in graph.exec_order:
            if name in skip:
                continue
            if name not in self.triples:
                graph._run_node(name, env, cond=cond)  # type: ignore[operator]
                continue
            op_name, res_name = self.triples[name]
            residual = env[graph.nodes_cfg[name]["inputs"]["tokens"]]
            norm_mod = getattr(graph, name)
            op_mod = getattr(graph, op_name)
            op_kw = {
                p: env[r] for p, r in graph.nodes_cfg[op_name].get("inputs", {}).items()
                if p != "tokens"
            }
            out_ports = tuple(getattr(op_mod, "output_ports", ()))
            primary_out = out_ports[0].name if out_ports else "output"
            res_out, raw_op = self.run_triple(
                op_name,
                residual,
                cond,
                norm_mod,
                lambda h, m=op_mod, kw=op_kw: call_mod(m, {**kw, "tokens": h}, False),
                primary_out=primary_out,
            )
            graph._store_outputs(op_name, op_mod, raw_op, env)  # type: ignore[operator]
            env[f"{res_name}.output"] = res_out
            skip.update((op_name, res_name))
