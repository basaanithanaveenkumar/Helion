"""Single-level segment gradient checkpointer for linear multi-layer GraphModule stages."""

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint


class SegmentCheckpointer:
    """Flattens a linear stage ``GraphModule`` and wraps every N layers in one checkpoint."""

    @staticmethod
    def _is_graph_mod(mod: Any) -> bool:
        return (
            isinstance(mod, nn.Module)
            and hasattr(mod, "exec_order")
            and hasattr(mod, "nodes_cfg")
            and hasattr(mod, "spec")
        )

    @classmethod
    def _check_child(
        cls, name: str, cfg: Mapping[str, Any], child: Any
    ) -> tuple[str, set[str]] | None:
        if isinstance(child, nn.ModuleList):
            if not child or not all(cls._is_graph_mod(m) for m in child):
                return None
            out_ports = tuple(getattr(child[0], "output_ports", ()))
            if not out_ports or any(not getattr(m, "output_ports", ()) for m in child):
                return None
            primary = out_ports[0].name
            allowed = {f"{name}.{primary}"}
            allowed.update(f"{name}.{p}" for p in (cfg.get("collect") or ()))
            return primary, allowed
        if not cls._is_graph_mod(child):
            return None
        out_ports = tuple(getattr(child, "output_ports", ()))
        if not out_ports:
            return None
        primary = out_ports[0].name
        allowed = {f"{name}.{p.name}" for p in out_ports}
        return primary, allowed

    @classmethod
    def can_checkpoint(cls, graph: Any) -> bool:
        """Return True when ``graph`` is a linear stage block safe for segment checkpointing."""
        if not cls._is_graph_mod(graph) or graph.level != "block":
            return False
        if graph.spec.get("norm_position") is not None or hasattr(graph, "elr_modulator"):
            return False
        inputs_spec = graph.spec.get("inputs", {})
        if not graph.exec_order or len(inputs_spec) != 1:
            return False
        expected_src = next(iter(inputs_spec.keys()))
        allowed_outputs: set[str] = set()
        for name in graph.exec_order:
            cfg = graph.nodes_cfg[name]
            node_inputs = cfg.get("inputs", {})
            if cfg.get("loop") is not None or len(node_inputs) != 1:
                return False
            if next(iter(node_inputs.values())) != expected_src:
                return False
            checked = cls._check_child(name, cfg, getattr(graph, name, None))
            if checked is None:
                return False
            primary, node_allowed = checked
            allowed_outputs.update(node_allowed)
            expected_src = f"{name}.{primary}"
        return all(o.get("from") in allowed_outputs for o in graph.outputs_cfg.values())

    @staticmethod
    def _flatten_steps(graph: Any) -> tuple[list[tuple[Any, ...]], str, str]:
        needed = {o["from"] for o in graph.outputs_cfg.values()}
        steps: list[tuple[Any, ...]] = []
        last_name, last_primary = "", ""
        for node_idx, name in enumerate(graph.exec_order):
            cfg, child = graph.nodes_cfg[name], getattr(graph, name)
            in_port = next(iter(cfg["inputs"].keys()))
            is_last_node = node_idx == len(graph.exec_order) - 1
            if isinstance(child, nn.ModuleList):
                first_ports = tuple(getattr(child[0], "output_ports", ()))
                primary = str(first_ports[0].name)
                collect_ports = tuple(cfg.get("collect") or ())
                for idx, sub in enumerate(child):
                    keep_prim = (
                        idx == len(child) - 1
                        and not is_last_node
                        and f"{name}.{primary}" in needed
                    )
                    steps.append((name, sub, in_port, primary, collect_ports, True, keep_prim))
                last_name, last_primary = name, primary
                continue
            out_ports = tuple(getattr(child, "output_ports", ()))
            primary = out_ports[0].name
            extras = tuple(
                p.name for p in out_ports
                if p.name != primary and f"{name}.{p.name}" in needed
            )
            keep_prim = not is_last_node and f"{name}.{primary}" in needed
            steps.append((name, child, in_port, primary, extras, False, keep_prim))
            last_name, last_primary = name, primary
        return steps, last_name, last_primary

    @staticmethod
    def _exec_steps(
        graph: Any,
        seg: list[tuple[Any, ...]],
        h: Tensor,
        seg_cond: Tensor | None,
    ) -> Tensor | tuple[Tensor, ...]:
        captured: list[Tensor] = []
        cur = h  # (B, T, D)
        for _name, sub, in_port, primary, extras, _is_coll, keep_prim in seg:
            raw = graph._call_mod(sub, {in_port: cur}, use_ckpt=False, cond=seg_cond)
            raw_map = raw if isinstance(raw, Mapping) else {primary: raw}
            cur = raw_map[primary]  # (B, T, D)
            for port in extras:
                captured.append(raw_map[port])
            if keep_prim:
                captured.append(cur)
        return (cur, *captured) if captured else cur

    @classmethod
    def _run_segment(
        cls,
        graph: Any,
        seg: list[tuple[Any, ...]],
        hidden: Tensor,
        cond: Tensor | None,
        env: dict[str, Any],
        collected: dict[tuple[str, str], list[Tensor]],
    ) -> Tensor:
        slots: list[tuple[str, str, bool]] = []
        for name, _sub, _in, primary, extras, is_coll, keep_prim in seg:
            slots.extend((name, port, is_coll) for port in extras)
            if keep_prim:
                slots.append((name, primary, False))
        recomputing = [False]

        def _exec_seg(h: Tensor, *cond_args: Tensor) -> Tensor | tuple[Tensor, ...]:
            seg_cond = cond_args[0] if cond_args else None
            diag = getattr(graph, "diagnostics", None)
            if recomputing[0] and diag is not None and hasattr(diag, "recording"):
                prev_rec = diag.recording
                diag.recording = False
                try:
                    return cls._exec_steps(graph, seg, h, seg_cond)
                finally:
                    diag.recording = prev_rec
            out_seg = cls._exec_steps(graph, seg, h, seg_cond)
            recomputing[0] = True
            return out_seg

        args: tuple[Tensor, ...] = (hidden, cond) if cond is not None else (hidden,)
        out = checkpoint(_exec_seg, *args, use_reentrant=False)
        if not slots:
            return out[0] if isinstance(out, tuple) else out  # (B, T, D)
        for (name, port, is_coll), val in zip(slots, out[1:], strict=True):
            if is_coll:
                collected.setdefault((name, port), []).append(val)
            else:
                env[f"{name}.{port}"] = val
        return out[0]  # (B, T, D)

    @classmethod
    def run(
        cls,
        graph: Any,
        env: dict[str, Any],
        cond: Tensor | None,
        segment_size: int,
    ) -> None:
        """Execute ``graph`` in contiguous checkpointed segments of ``segment_size`` layers."""
        stage_in = next(iter(graph.spec["inputs"].keys()))
        hidden: Tensor = env[stage_in]  # (B, T, D)
        steps, last_name, last_primary = cls._flatten_steps(graph)
        chunk = max(1, int(segment_size))
        collected: dict[tuple[str, str], list[Tensor]] = {}
        # Step 1: run contiguous chunks of layers under single-level checkpointing.
        for start in range(0, len(steps), chunk):
            seg = steps[start : start + chunk]
            hidden = cls._run_segment(graph, seg, hidden, cond, env, collected)
        # Step 2: publish final primary output and stack collected per-layer ports.
        env[f"{last_name}.{last_primary}"] = hidden
        for (name, port), values in collected.items():
            env[f"{name}.{port}"] = torch.stack(values, dim=0)  # (num_layers, ...)
