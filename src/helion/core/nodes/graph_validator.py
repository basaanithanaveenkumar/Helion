"""Static load/build validator for Section 9 YAML block and model node graphs."""

from collections.abc import Mapping
from typing import Any

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.errors.cycle_error import CycleError
from helion.core.errors.dtype_mismatch_error import DTypeMismatchError
from helion.core.errors.hierarchy_error import HierarchyError
from helion.core.errors.missing_input_error import MissingInputError
from helion.core.errors.output_contract_error import OutputContractError
from helion.core.errors.shape_mismatch_error import ShapeMismatchError
from helion.core.errors.unexpected_input_error import UnexpectedInputError
from helion.core.errors.unknown_reference_error import UnknownReferenceError
from helion.core.errors.unknown_type_error import UnknownTypeError
from helion.core.ports.port_spec import PortSpec
from helion.core.registry import BLOCKS, LAYERS, MODELS

_ALLOWED_NODE_KEYS = {"inputs", "nodes", "outputs", "direct_layers", "bindings", "level", "norm_position"}  # noqa: E501


class GraphValidator:
    """Validates hierarchy, ports, references, cycles, and repeat contracts on node YAML."""

    def __init__(self, block_defs: Mapping[str, dict[str, Any]] | None = None) -> None:
        """Store optional YAML-defined block specs for nested resolution."""
        self.block_defs: dict[str, dict[str, Any]] = dict(block_defs or {})

    def _classify_type(self, t: str, path: str) -> str:
        if t in self.block_defs or t in BLOCKS:
            return "block"
        if t in LAYERS or t in MODELS:
            return "layer" if t in LAYERS else "model"
        raise UnknownTypeError(f"{path}: unknown node type '{t}'.")

    def _check_hierarchy(
        self, parent_lvl: str, child_lvl: str, name: str, ctype: str, direct: set[str], path: str
    ) -> None:
        if parent_lvl == "layer":
            raise HierarchyError(f"{path}: leaf layer cannot contain child '{name}'.")
        if parent_lvl == "block" and child_lvl == "model":
            raise HierarchyError(f"{path}.{name}: block cannot contain model '{ctype}'.")
        if parent_lvl == "model" and child_lvl == "layer" and name not in direct:
            msg = f"{path}.{name}: bare layer '{ctype}' requires listing in direct_layers."
            raise HierarchyError(msg)

    def _spec_ports(self, raw: Mapping[str, Any]) -> tuple[PortSpec, ...]:
        return tuple(PortSpec(n, tuple(p["shape"]), p["dtype"], bool(p.get("optional")))
                     for n, p in raw.items())

    def _resolve_ports(self, ctype: str, clvl: str) -> tuple[tuple[PortSpec, ...], ...]:
        if ctype in self.block_defs:
            sp = self.block_defs[ctype]
            in_ports = self._spec_ports(sp.get("inputs", {}))
            out_ports = self._spec_ports(sp.get("outputs", {}))
            return in_ports, out_ports
        if clvl == "layer":
            reg = LAYERS
        elif clvl == "block":
            reg = BLOCKS
        else:
            reg = MODELS
        cls = reg.get(ctype)
        in_ports = tuple(getattr(cls, "input_ports", ()))
        out_ports = tuple(getattr(cls, "output_ports", ()))
        return in_ports, out_ports

    def _validate_ref(
        self, ref: str, parent_in: Mapping[str, Any], nodes: Mapping[str, Any],
        node_outs: Mapping[str, Mapping[str, PortSpec]], path: str, port: str,
    ) -> tuple[PortSpec, str | None]:
        if not isinstance(ref, str) or not ref:
            raise UnknownReferenceError(f"{path}, input '{port}': empty reference.")
        if ref.startswith(("model.", "batch.")):
            raise UnknownReferenceError(f"{path}, '{port}': '{ref}' is loss/metric only.")
        if "." not in ref:
            if ref not in parent_in:
                raise UnknownReferenceError(f"{path}, input '{port}': unknown input '{ref}'.")
            p = parent_in[ref]
            return PortSpec(ref, tuple(p["shape"]), p["dtype"]), None
        parts = ref.split(".")
        if len(parts) != 2:
            raise UnknownReferenceError(f"{path}, input '{port}': illegal child path '{ref}'.")
        sib, sib_port = parts
        if sib not in nodes:
            raise UnknownReferenceError(f"{path}, input '{port}': unknown node '{sib}'.")
        outs = node_outs.get(sib, {})
        if outs and sib_port not in outs:
            raise UnknownReferenceError(f"{path}, input '{port}': '{sib}' lacks '{sib_port}'.")
        return outs.get(sib_port) or PortSpec(sib_port, ("...",), "floating"), sib

    def _check_compat(self, src: PortSpec, dst: PortSpec, path: str, port: str, ref: str) -> None:
        # Step 1: check dtype equality.
        d_msg = f"{path}, input '{port}': expected '{dst.dtype}' from '{ref}', got '{src.dtype}'."
        if src.dtype != dst.dtype:
            raise DTypeMismatchError(d_msg)
        # Step 2: check rank compatibility accounting for leading '...' ellipsis.
        src_el = src.shape[:1] == ("...",)
        dst_el = dst.shape[:1] == ("...",)
        if dst_el and not src_el:
            src_rank = len(src.shape) - int(src_el)
            dst_rank = len(dst.shape) - int(dst_el)
            rank_bad = src_rank < dst_rank
        elif not (src_el or dst_el):
            rank_bad = len(src.shape) != len(dst.shape)
        else:
            rank_bad = False
        # Step 3: check concrete integer dimensions match positionally.
        dims_bad = any(
            isinstance(s, int) and isinstance(d, int) and s != d
            for s, d in zip(src.shape, dst.shape, strict=False)
        )
        if rank_bad or dims_bad:
            raise ShapeMismatchError(f"{path}, input '{port}': expected {list(dst.shape)} "
                                     f"from '{ref}', got {list(src.shape)}.")

    def _topo_sort(self, nodes: Mapping[str, Any], deps: dict[str, set[str]],
                   path: str) -> list[str]:
        order, visiting, visited = [], set(), set()
        def _visit(name: str) -> None:
            if name in visited:
                return
            if name in visiting:
                raise CycleError(f"{path}: cycle detected involving node '{name}'.")
            visiting.add(name)
            for dep in sorted(deps.get(name, set())):
                _visit(dep)
            visiting.remove(name)
            visited.add(name)
            order.append(name)
        for name in nodes:
            _visit(name)
        return order

    def _check_node_inputs(
        self, name: str, cfg: dict[str, Any], in_ports: tuple[PortSpec, ...],
        parent_in: Mapping[str, Any], nodes: Mapping[str, Any],
        node_outs: Mapping[str, Mapping[str, PortSpec]], path: str,
    ) -> tuple[set[str], set[str]]:
        provided = cfg.get("inputs", {})
        if not isinstance(provided, dict):
            raise ConfigSchemaError(f"{path}.{name}: 'inputs' must be a mapping.")
        dmap, deps, used = {p.name: p for p in in_ports}, set(), set()
        if dmap:
            for key in provided:
                if key not in dmap:
                    raise UnexpectedInputError(f"{path}.{name}, input '{key}': undeclared input.")
            for p in in_ports:
                if not p.optional and p.name not in provided:
                    raise MissingInputError(f"{path}.{name}, input '{p.name}': required.")
        for port_name, ref in provided.items():
            src, sib = self._validate_ref(
                ref, parent_in, nodes, node_outs, f"{path}.{name}", port_name
            )
            if sib is not None:
                deps.add(sib)
            else:
                used.add(ref)
            if port_name in dmap:
                self._check_compat(src, dmap[port_name], f"{path}.{name}", port_name, ref)
        return deps, used

    def _collect_children(
        self, nodes: Mapping[str, Any], level: str, direct: set[str], path: str
    ) -> tuple[dict[str, tuple[PortSpec, ...]], dict[str, dict[str, PortSpec]]]:
        in_map: dict[str, tuple[PortSpec, ...]] = {}
        out_map: dict[str, dict[str, PortSpec]] = {}
        for name, cfg in nodes.items():
            if not isinstance(cfg, dict) or "type" not in cfg:
                raise ConfigSchemaError(f"{path}.{name}: node must define 'type'.")
            c_lvl = self._classify_type(str(cfg["type"]), f"{path}.{name}")
            self._check_hierarchy(level, c_lvl, name, str(cfg["type"]), direct, path)
            in_p, out_p = self._resolve_ports(str(cfg["type"]), c_lvl)
            outs = {p.name: p for p in out_p}
            s_n, l_n = cfg.get("stack"), cfg.get("loop")
            if s_n is not None and l_n is not None:
                raise ConfigSchemaError(f"{path}.{name}: cannot set both 'stack' and 'loop'.")
            rep, raw_col = int(s_n or l_n or cfg.get("repeat", 1)), cfg.get("collect")
            if rep < 1 or (raw_col is not None and not isinstance(raw_col, list)):
                raise ConfigSchemaError(f"{path}.{name}: bad 'stack'/'loop' or 'collect' value.")
            if raw_col and rep <= 1:
                raise ConfigSchemaError(f"{path}.{name}: 'collect' requires stack/loop > 1.")
            for col in (raw_col or []):
                if col not in outs:
                    raise UnknownReferenceError(f"{path}.{name}: collect port '{col}' missing.")
                p = outs[col]
                outs[col] = PortSpec(col, (rep, *p.shape), p.dtype, p.optional)
            in_map[name], out_map[name] = in_p, outs
            for ip in (p for p in in_p if rep > 1 and p.name in outs):
                self._check_compat(outs[ip.name], ip, f"{path}.{name}", ip.name, "repeat")
        return in_map, out_map

    def validate(self, spec: dict[str, Any], level: str, node_path: str) -> list[str]:
        """Validate a block or model YAML spec and return topological child execution order."""
        if extra := (set(spec) - _ALLOWED_NODE_KEYS):
            raise ConfigSchemaError(f"{node_path}: unknown keys {sorted(extra)}.")
        parent_in, nodes = spec.get("inputs", {}), spec.get("nodes", {})
        if not isinstance(nodes, dict) or not nodes:
            raise ConfigSchemaError(f"{node_path}: 'nodes' must be a non-empty mapping.")
        in_map, out_map = self._collect_children(nodes, level, set(spec.get("direct_layers", [])),
                                                 node_path)
        deps: dict[str, set[str]] = {}
        used: set[str] = set()
        for name, cfg in nodes.items():
            deps[name], u = self._check_node_inputs(name, cfg, in_map[name], parent_in,
                                                    nodes, out_map, node_path)
            used |= u
        if unused := (set(parent_in) - used):
            raise MissingInputError(f"{node_path}: unused parent input(s) {sorted(unused)}.")
        for on, oc in spec.get("outputs", {}).items():
            if not isinstance(oc, dict) or "from" not in oc:
                raise OutputContractError(f"{node_path}: output '{on}' missing 'from'.")
            sp, _ = self._validate_ref(oc["from"], parent_in, nodes, out_map, node_path, on)
            if "shape" in oc and "dtype" in oc:
                self._check_compat(sp, PortSpec(on, tuple(oc["shape"]), oc["dtype"]),
                                   node_path, on, oc["from"])
        return self._topo_sort(nodes, deps, node_path)
