"""Expands Section 9.3 sequential model YAML (defaults/vars, norm_position, collect) into graphs."""

import copy
import inspect
import re
from collections.abc import Mapping
from typing import Any

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.errors.cycle_error import CycleError
from helion.core.errors.unknown_type_error import UnknownTypeError
from helion.core.registry import BLOCKS, LAYERS

_VAR_EXACT = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
_VAR_EMBED = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_OP_ALIASES = {"swiglu_ffn": "swiglu", "moe_ffn": "deepseek_moe"}
_RESIDUAL_OPS = {"self_attn", "cross_attn", "ffn"}
_META = {"name", "type", "repeat", "share_weights", "use_gradient_checkpointing",
         "inputs", "collect"}


class SequentialModelExpander:
    """Compiles ``defaults``/``vars`` + ``blocks`` + ``models.<name>.sequence`` into graphs."""

    @staticmethod
    def is_sequential_model(spec: Mapping[str, Any]) -> bool:
        """Return True when ``spec`` uses the Section 9.3 sequential ``models:`` format."""
        return isinstance(spec, Mapping) and "models" in spec and "nodes" not in spec

    def _substitute(self, val: Any, vmap: Mapping[str, Any]) -> Any:
        if isinstance(val, str):
            if (ex := _VAR_EXACT.match(val)) is not None:
                if (n := ex.group(1)) not in vmap:
                    raise ConfigSchemaError(f"Unknown variable '${{{n}}}' in model config.")
                return copy.deepcopy(vmap[n])
            return _VAR_EMBED.sub(lambda m: str(self._get_var(m.group(1), vmap)), val)
        if isinstance(val, list):
            return [self._substitute(x, vmap) for x in val]
        if isinstance(val, dict):
            return {k: self._substitute(v, vmap) for k, v in val.items()}
        return val

    def _get_var(self, name: str, vmap: Mapping[str, Any]) -> Any:
        if name not in vmap:
            raise ConfigSchemaError(f"Unknown variable '${{{name}}}' in model config.")
        return vmap[name]

    def _apply_dotted(self, target: dict[str, Any], dotted: str, value: Any) -> None:
        parts, cur = dotted.split("."), target
        for key in parts[:-1]:
            if key not in cur or not isinstance(cur[key], dict):
                cur[key] = {}
            cur = cur[key]
        cur[parts[-1]] = copy.deepcopy(value)

    def _inject_defaults(self, cfg: dict[str, Any], t_name: str, defs: Mapping[str, Any]) -> None:
        if not defs:
            return
        for reg in (BLOCKS, LAYERS):
            if t_name not in reg:
                continue
            params = inspect.signature(reg.get(t_name).__init__).parameters
            cfg.update({k: copy.deepcopy(v) for k, v in defs.items()
                        if k in params and k not in cfg})
            if "dim" in params and "dim" not in cfg and "model_dim" in defs:
                cfg["dim"] = copy.deepcopy(defs["model_dim"])
            return

    def _resolve_block(self, name: str, raw: Mapping[str, Any], seen: set[str]) -> dict[str, Any]:
        if name in seen:
            raise CycleError(f"Circular block 'base' inheritance involving '{name}'.")
        if name not in raw:
            raise UnknownTypeError(f"Block '{name}' is not defined in 'blocks'.")
        spec = copy.deepcopy(raw[name])
        if "base" not in spec:
            return dict(spec)
        base_name, overrides = str(spec.pop("base")), spec.pop("overrides", {}) or {}
        if not isinstance(overrides, dict):
            raise ConfigSchemaError(f"Block '{name}': 'overrides' must be a mapping.")
        merged = self._resolve_block(base_name, raw, seen | {name})
        for key, val in overrides.items():
            self._apply_dotted(merged, str(key), val)
        return {**merged, **spec}

    def _normalize_op(self, op: str, cfg: dict[str, Any], defs: Mapping[str, Any]) -> Any:
        out = copy.deepcopy(cfg)
        out["type"] = _OP_ALIASES.get(str(out.get("type", "")), str(out.get("type", "")))
        if isinstance(pe := out.pop("positional_encoding", None), dict):
            out["use_rope"] = str(pe.get("type", "rope")) == "rope"
            for src_k, dst_k in (("max_seq_len", "max_seq_len"), ("theta", "rope_base"),
                                 ("base", "rope_base")):
                if src_k in pe and dst_k not in out:
                    out[dst_k] = pe[src_k]
        if not out["type"]:
            raise ConfigSchemaError(f"Operation '{op}' must declare 'type'.")
        self._inject_defaults(out, out["type"], defs)
        return out

    def _has_port(self, t_name: str, port_name: str) -> bool:
        for reg in (BLOCKS, LAYERS):
            if t_name in reg:
                return any(p.name == port_name for p in reg.get(t_name).output_ports)
        return False

    def _validate_layer(self, name: str, spec: dict[str, Any]) -> tuple[str, list[str], Any]:
        if (norm_pos := spec.get("norm_position")) not in ("pre", "post"):
            raise ConfigSchemaError(f"Block '{name}': 'norm_position' must be 'pre' or 'post'.")
        order, ops = spec.get("operation_order"), spec.get("ops")
        if not isinstance(order, list) or not order or not isinstance(ops, dict) or not ops:
            raise ConfigSchemaError(f"Block '{name}': requires non-empty operation_order & ops.")
        miss, unused = [op for op in order if op not in ops], sorted(set(ops) - set(order))
        if miss or unused:
            raise ConfigSchemaError(f"Block '{name}': missing={miss}, unused={unused}.")
        return norm_pos, order, ops

    def _expand_transformer_layer(
        self, name: str, spec: dict[str, Any], defs: Mapping[str, Any]
    ) -> dict[str, Any]:
        norm_pos, order, ops = self._validate_layer(name, spec)
        is_pre, nodes, stream, res_src = norm_pos == "pre", {}, "tokens", "tokens"
        out_map: dict[str, dict[str, Any]] = {}
        tok = {"shape": ["B", "T", "D"], "dtype": "floating"}
        ctx_in = {"context": {"shape": ["B", "S", "D"], "dtype": "floating"}}
        b_in = {"tokens": tok, **(ctx_in if "cross_attn" in order else {})}
        for i, op in enumerate(order):
            nn_id, cfg = f"{op}_{i}", self._normalize_op(op, ops[op], defs)
            op_in, res_src = stream, (stream if (is_pre and op == "norm") else res_src)
            ctx_wire = {"context": "context"} if op == "cross_attn" else {}
            cfg["inputs"] = {"tokens": op_in, **ctx_wire}
            nodes[nn_id] = cfg
            if self._has_port(cfg["type"], "seq_aux_loss"):
                if "aux_loss" in out_map:
                    raise ConfigSchemaError(f"Block '{name}': multiple aux_loss ops unsupported.")
                ref = f"{nn_id}.seq_aux_loss"
                out_map["aux_loss"] = {"from": ref, "shape": [], "dtype": "floating"}
            if op in _RESIDUAL_OPS:
                r_in = {"left": res_src if is_pre else op_in, "right": f"{nn_id}.output"}
                nodes[f"res_{i}"], stream = {"type": "add", "inputs": r_in}, f"res_{i}.output"
            else:
                stream = f"{nn_id}.output"
        outs = {"tokens": {"from": stream, **tok}, **out_map}
        return {"inputs": b_in, "nodes": nodes, "outputs": outs}

    def _primary_ports(self, t_name: str, b_defs: Mapping[str, dict[str, Any]]) -> tuple[str, str]:
        if t_name in b_defs:
            sp = b_defs[t_name]
            return (next(iter(sp.get("inputs", {})), "tokens"),
                    next(iter(sp.get("outputs", {})), "tokens"))
        for reg in (BLOCKS, LAYERS):
            if t_name in reg:
                cls = reg.get(t_name)
                ip, op = getattr(cls, "input_ports", ()), getattr(cls, "output_ports", ())
                return (ip[0].name if ip else "tokens"), (op[0].name if op else "output")
        raise UnknownTypeError(f"Unknown sequence block/layer type '{t_name}'.")

    def _expand_sequence(
        self, m_name: str, mspec: dict[str, Any], b_defs: Mapping[str, dict[str, Any]],
        defs: Mapping[str, Any],
    ) -> dict[str, Any]:
        seq, m_inputs = mspec.get("sequence"), mspec.get("inputs", {})
        if not isinstance(seq, list) or not seq or not isinstance(m_inputs, dict) or not m_inputs:
            raise ConfigSchemaError(f"Model '{m_name}': requires non-empty inputs and sequence.")
        prev_out, nodes = next(iter(m_inputs)), {}
        for entry in seq:
            if not isinstance(entry, dict) or not {"name", "type"}.issubset(entry):
                raise ConfigSchemaError(f"Model '{m_name}': sequence items need name & type.")
            n_name, n_type = str(entry["name"]), str(entry["type"])
            in_port, out_port = self._primary_ports(n_type, b_defs)
            raw_in = dict(entry.get("inputs", {}) or {})
            if "tokens" in raw_in and in_port != "tokens":
                raw_in[in_port] = raw_in.pop("tokens")
            raw_in.setdefault(in_port, prev_out)
            node = {k: v for k, v in entry.items() if k not in _META}
            if n_type in b_defs and node:
                raise ConfigSchemaError(f"Model '{m_name}.{n_name}': unknown keys {sorted(node)}.")
            self._inject_defaults(node, n_type, defs)
            node.update({"type": n_type, "inputs": raw_in})
            node.update({k: entry[k] for k in ("repeat", "share_weights", "collect",
                                               "use_gradient_checkpointing") if k in entry})
            nodes[n_name], prev_out = node, f"{n_name}.{out_port}"
        return {"inputs": m_inputs, "nodes": nodes, "outputs": mspec.get("outputs", {})}

    def expand(
        self, raw_spec: dict[str, Any], external_blocks: Mapping[str, dict[str, Any]] | None = None
    ) -> tuple[str, dict[str, Any], dict[str, dict[str, Any]]]:
        """Expand sequential YAML into ``(model_name, model_graph_spec, merged_block_defs)``."""
        if extra := (set(raw_spec) - {"defaults", "vars", "blocks", "models"}):
            raise ConfigSchemaError(f"Unknown top-level keys: {sorted(extra)}.")
        defs, vars_map = raw_spec.get("defaults", {}) or {}, raw_spec.get("vars", {}) or {}
        if not isinstance(defs, dict) or not isinstance(vars_map, dict):
            raise ConfigSchemaError("'defaults' and 'vars' must be mappings.")
        resolved = self._substitute(
            {k: v for k, v in raw_spec.items() if k not in ("vars", "defaults")}, vars_map
        )
        merged = dict(external_blocks or {})
        for b_name in (raw_blocks := resolved.get("blocks", {}) or {}):
            b_spec = self._resolve_block(b_name, raw_blocks, set())
            merged[b_name] = (self._expand_transformer_layer(b_name, b_spec, defs)
                              if b_spec.get("type") == "transformer_layer" else b_spec)
        if not isinstance(models := resolved.get("models", {}), dict) or not models:
            raise ConfigSchemaError("Sequential model YAML must declare a non-empty 'models' map.")
        m_name = next(iter(models))
        return m_name, self._expand_sequence(m_name, models[m_name], merged, defs), merged
