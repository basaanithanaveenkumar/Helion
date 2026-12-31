"""Expands Section 9.3 sequential models (defaults, stack/loop, sequence blocks) into graphs."""

import copy
import re
from collections.abc import Mapping
from typing import Any

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.errors.cycle_error import CycleError
from helion.core.errors.unknown_type_error import UnknownTypeError
from helion.core.nodes.elr_loop_runner import ElrLoopRunner
from helion.core.nodes.layer_expander import LayerExpander
from helion.core.registry import BLOCKS, LAYERS

_VAR_EXACT = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
_VAR_EMBED = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_FORBIDDEN_DEFAULTS = {"dropout", "bias", "eps"}
_ENTRY_META = {
    "name", "type", "stack", "loop", "loop_mode", "max_loops", "d_cond", "low_rank", "repeat",
    "entry_shift", "loop1_scale", "route_replay", "share_weights", "use_gradient_checkpointing",
    "inputs", "collect",
}


class SequentialModelExpander:
    """Compiles ``defaults`` + ``blocks`` + ``models.<name>.sequence`` into Section 9 graphs."""

    def __init__(self) -> None:
        """Create a sequential expander backed by ``LayerExpander``."""
        self.layer_expander = LayerExpander()

    @staticmethod
    def is_sequential_model(spec: Mapping[str, Any]) -> bool:
        """Return True when ``spec`` uses the Section 9.3 sequential ``models:`` format."""
        return isinstance(spec, Mapping) and "models" in spec and "nodes" not in spec

    def _reject_placeholders(self, val: Any, path: str = "config") -> None:
        if isinstance(val, str) and "<from_code>" in val:
            raise ConfigSchemaError(f"{path}: unresolved '<from_code>' placeholder.")
        if isinstance(val, list):
            for i, item in enumerate(val):
                self._reject_placeholders(item, f"{path}[{i}]")
        elif isinstance(val, dict):
            for k, v in val.items():
                self._reject_placeholders(v, f"{path}.{k}")

    def _substitute(self, val: Any, vmap: Mapping[str, Any]) -> Any:
        if isinstance(val, str):
            if (ex := _VAR_EXACT.match(val)) is not None:
                return copy.deepcopy(self._get_var(ex.group(1), vmap))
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

    def _primary_ports(self, t_name: str, b_defs: Mapping[str, dict[str, Any]]) -> tuple[str, str]:
        if t_name in b_defs:
            sp = b_defs[t_name]
            in_p = next(iter(sp.get("inputs", {})), "tokens")
            return in_p, next(iter(sp.get("outputs", {})), "tokens")
        for reg in (BLOCKS, LAYERS):
            if t_name in reg:
                cls = reg.get(t_name)
                ip, op = getattr(cls, "input_ports", ()), getattr(cls, "output_ports", ())
                return (ip[0].name if ip else "tokens"), (op[0].name if op else "output")
        raise UnknownTypeError(f"Unknown sequence block/layer type '{t_name}'.")

    def _parse_repeat(self, entry: dict[str, Any], path: str) -> tuple[int | None, int | None]:
        if "repeat" in entry:
            raise ConfigSchemaError(f"{path}: bare 'repeat' is disallowed; use 'stack' or 'loop'.")
        if "stack" in entry and "loop" in entry:
            raise ConfigSchemaError(f"{path}: entry cannot set both 'stack' and 'loop'.")
        stack_n = entry.get("stack")
        loop_n = entry.get("loop")
        if stack_n is not None and (not isinstance(stack_n, int) or stack_n < 1):
            raise ConfigSchemaError(f"{path}: 'stack' must be an integer >= 1.")
        if loop_n is not None and (not isinstance(loop_n, int) or loop_n < 1):
            raise ConfigSchemaError(f"{path}: 'loop' must be an integer >= 1.")
        ElrLoopRunner.validate_config(entry, loop_n, path)
        return stack_n, loop_n

    def _expand_sequence(
        self, m_name: str, mspec: dict[str, Any], b_defs: Mapping[str, dict[str, Any]],
        defs: Mapping[str, Any], layer_counts: Mapping[str, tuple[int, int]],
    ) -> tuple[dict[str, Any], int, int]:
        seq, m_inputs = mspec.get("sequence"), mspec.get("inputs", {})
        if not isinstance(seq, list) or not seq or not isinstance(m_inputs, dict) or not m_inputs:
            raise ConfigSchemaError(f"Model '{m_name}': requires non-empty inputs and sequence.")
        prev_out, nodes, uniq, eff = next(iter(m_inputs)), {}, 0, 0
        for entry in seq:
            if not isinstance(entry, dict) or not {"name", "type"}.issubset(entry):
                raise ConfigSchemaError(f"Model '{m_name}': sequence items need name & type.")
            n_name, n_type = str(entry["name"]), str(entry["type"])
            stack_n, loop_n = self._parse_repeat(entry, f"{m_name}.{n_name}")
            in_port, out_port = self._primary_ports(n_type, b_defs)
            raw_in = dict(entry.get("inputs", {}) or {})
            if "tokens" in raw_in and in_port != "tokens":
                raw_in[in_port] = raw_in.pop("tokens")
            raw_in.setdefault(in_port, prev_out)
            node = {k: v for k, v in entry.items() if k not in _ENTRY_META}
            if n_type in b_defs and node:
                raise ConfigSchemaError(f"Model '{m_name}.{n_name}': unknown keys {sorted(node)}.")
            if n_type == "token_embedding_block" and "positional_encoding" in node:
                if defs.get("positional_encoding") is not None:
                    raise ConfigSchemaError(f"Model '{m_name}': mixed RoPE/ALiBi and absolute PE.")
            self.layer_expander.inject_defaults(node, n_type, defs)
            node.update({"type": n_type, "inputs": raw_in})
            for k in ("stack", "loop", "loop_mode", "max_loops", "d_cond", "low_rank", "collect", "use_gradient_checkpointing", "entry_shift", "loop1_scale", "route_replay"):  # noqa: E501
                if k in entry:
                    node[k] = entry[k]
            if n_type == "deepseek_mtp_head":
                node.update({k: entry[k] for k in ("share_weights", "d_cond", "low_rank", "entry_shift", "loop1_scale") if k in entry})  # noqa: E501
            if entry.get("loop_mode") == "elr" and "model_dim" in defs:
                node["elr_model_dim"] = int(defs["model_dim"])
            nodes[n_name] = node
            if out_port == "tokens" or n_type in b_defs:
                prev_out = f"{n_name}.{out_port}"
            if (bc := layer_counts.get(n_type)) is not None and bc[0] > 0:
                b_uniq, b_eff = bc
                uniq += b_uniq * (stack_n if stack_n is not None else 1)
                eff += b_eff * (stack_n or loop_n or 1)
        return {"inputs": m_inputs, "nodes": nodes, "outputs": mspec.get("outputs", {})}, uniq, eff

    def _expand_blocks(
        self, raw_blocks: Mapping[str, Any], ext: Mapping[str, dict[str, Any]],
        defs: Mapping[str, Any],
    ) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[int, int]]]:
        merged: dict[str, dict[str, Any]] = dict(ext)
        counts: dict[str, tuple[int, int]] = {}
        for b_name in raw_blocks:
            b_spec = self._resolve_block(b_name, raw_blocks, set())
            if b_spec.get("type") == "transformer_layer":
                merged[b_name] = self.layer_expander.expand(b_name, b_spec, defs)
                counts[b_name] = (1, 1)
            elif "sequence" in b_spec:
                exp, uniq, eff = self._expand_sequence(b_name, b_spec, merged, defs, counts)
                merged[b_name] = exp
                counts[b_name] = (uniq, eff)
            else:
                merged[b_name] = b_spec
                counts[b_name] = (0, 0)
        return merged, counts

    def expand(
        self, raw_spec: dict[str, Any], external_blocks: Mapping[str, dict[str, Any]] | None = None
    ) -> tuple[str, dict[str, Any], dict[str, dict[str, Any]]]:
        """Expand sequential YAML into ``(model_name, model_graph_spec, merged_block_defs)``."""
        if extra := (set(raw_spec) - {"defaults", "vars", "blocks", "models"}):
            raise ConfigSchemaError(f"Unknown top-level keys: {sorted(extra)}.")
        self._reject_placeholders(raw_spec)
        defs, vars_map = raw_spec.get("defaults", {}) or {}, raw_spec.get("vars", {}) or {}
        if not isinstance(defs, dict) or not isinstance(vars_map, dict):
            raise ConfigSchemaError("'defaults' and 'vars' must be mappings.")
        if bad_defs := sorted(set(defs) & _FORBIDDEN_DEFAULTS):
            raise ConfigSchemaError(f"{bad_defs} cannot be in 'defaults'; set them on each op.")
        resolved = self._substitute(
            {k: v for k, v in raw_spec.items() if k not in ("vars", "defaults")}, vars_map
        )
        merged, counts = self._expand_blocks(resolved.get("blocks", {}) or {},
                                             external_blocks or {}, defs)
        if not isinstance(models := resolved.get("models", {}), dict) or not models:
            raise ConfigSchemaError("Sequential model YAML must declare a non-empty 'models' map.")
        m_name = next(iter(models))
        spec, uniq, eff = self._expand_sequence(m_name, models[m_name], merged, defs, counts)
        if "num_layers" in defs and int(defs["num_layers"]) != uniq:
            raise ConfigSchemaError(f"Model '{m_name}': defaults.num_layers={defs['num_layers']} != {uniq}.")  # noqa: E501
        if "effective_depth" in defs and int(defs["effective_depth"]) != eff:
            raise ConfigSchemaError(f"Model '{m_name}': defaults.effective_depth={defs['effective_depth']} != {eff}.")  # noqa: E501
        return m_name, spec, merged
