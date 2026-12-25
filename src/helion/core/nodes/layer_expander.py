"""Expands Section 9.3 ``transformer_layer`` blocks with derived pre/post norm_position."""

import copy
import inspect
from collections.abc import Mapping
from typing import Any

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.registry import BLOCKS, LAYERS

_OP_ALIASES = {"swiglu_ffn": "swiglu", "moe_ffn": "deepseek_moe"}
_RESIDUAL_OPS = {"self_attn", "cross_attn", "ffn"}


class LayerExpander:
    """Validates ``operation_order`` and compiles a ``transformer_layer`` into graph nodes."""

    @staticmethod
    def derive_norm_position(order: list[str], name: str) -> str:
        """Derive ``'pre'`` or ``'post'`` strictly from ``operation_order``."""
        res_idxs = [i for i, op in enumerate(order) if op in _RESIDUAL_OPS]
        if not res_idxs:
            raise ConfigSchemaError(f"Block '{name}': operation_order lacks attn/ffn op.")
        is_pre = all(i > 0 and order[i - 1] == "norm" for i in res_idxs)
        is_post = all(i + 1 < len(order) and order[i + 1] == "norm" for i in res_idxs)
        expected_len = len(res_idxs) * 2
        if is_pre and len(order) == expected_len:
            return "pre"
        if is_post and len(order) == expected_len:
            return "post"
        raise ConfigSchemaError(
            f"Block '{name}': operation_order {order} is neither valid pre-norm nor post-norm."
        )

    @staticmethod
    def inject_defaults(cfg: dict[str, Any], t_name: str, defs: Mapping[str, Any]) -> None:
        """Fill missing constructor parameters from ``defaults`` (mapping ``model_dim -> dim``)."""
        for reg in (BLOCKS, LAYERS):
            if t_name not in reg:
                continue
            params = inspect.signature(reg.get(t_name).__init__).parameters
            for k, v in defs.items():
                if k == "positional_encoding" and t_name == "token_embedding_block":
                    continue
                if k in params and k not in cfg:
                    cfg[k] = copy.deepcopy(v)
            if "dim" in params and "dim" not in cfg and "model_dim" in defs:
                cfg["dim"] = copy.deepcopy(defs["model_dim"])
            if "bias" in cfg and "use_bias" in params and "use_bias" not in cfg:
                cfg["use_bias"] = cfg.pop("bias")
            return

    def _has_port(self, t_name: str, port_name: str) -> bool:
        for reg in (BLOCKS, LAYERS):
            if t_name in reg:
                return any(p.name == port_name for p in reg.get(t_name).output_ports)
        return False

    def _apply_pe(self, cfg: dict[str, Any], pe: Any) -> None:
        if pe is None:
            cfg["use_rope"] = False
            return
        if not isinstance(pe, dict):
            raise ConfigSchemaError("positional_encoding must be a mapping or null.")
        cfg["use_rope"] = str(pe.get("type", "rope")) == "rope"
        for src_k, dst_k in (
            ("max_seq_len", "max_seq_len"), ("theta", "rope_base"), ("base", "rope_base"),
        ):
            if src_k in pe and dst_k not in cfg:
                cfg[dst_k] = pe[src_k]

    def _normalize_op(
        self, op: str, raw_cfg: dict[str, Any], defs: Mapping[str, Any]
    ) -> dict[str, Any]:
        out = copy.deepcopy(raw_cfg)
        raw_type = str(out.get("type", ""))
        if not raw_type:
            raise ConfigSchemaError(f"Operation '{op}' must declare 'type'.")
        out["type"] = _OP_ALIASES.get(raw_type, raw_type)
        if "qk_norm" in out:
            qk = out.pop("qk_norm")
            out["use_qk_norm"] = bool(qk) if not isinstance(qk, dict) else True
        if "output_gate" in out:
            og = out.pop("output_gate")
            out["use_output_gate"] = bool(og) if not isinstance(og, dict) else True
        if "router" in out and isinstance(out["router"], dict):
            rc = out.pop("router")
            if "scoring" in rc or "type" in rc:
                out.setdefault("router_scoring", rc.get("scoring", rc.get("type")))
            if "balancing" in rc:
                out.setdefault("router_balancing", rc["balancing"])
            if "z_loss_coeff" in rc:
                out.setdefault("router_z_loss_coeff", rc["z_loss_coeff"])
        if "positional_encoding" in out:
            self._apply_pe(out, out.pop("positional_encoding"))
        elif op in ("self_attn", "cross_attn") and "positional_encoding" in defs:
            self._apply_pe(out, defs["positional_encoding"])
        if out["type"] in LAYERS and "use_rope" in out:
            if "use_rope" not in inspect.signature(LAYERS.get(out["type"]).__init__).parameters:
                out.pop("use_rope")
        self.inject_defaults(out, out["type"], defs)
        return out

    def _validate_spec(self, name: str, spec: dict[str, Any]) -> tuple[str, list[str], Any]:
        if extra := (set(spec) - {"type", "operation_order", "ops"}):
            raise ConfigSchemaError(f"Block '{name}': unknown/disallowed keys {sorted(extra)}.")
        order, ops = spec.get("operation_order"), spec.get("ops")
        if not isinstance(order, list) or not order or not isinstance(ops, dict) or not ops:
            raise ConfigSchemaError(f"Block '{name}': requires non-empty operation_order & ops.")
        miss = [op for op in order if op not in ops]
        unused = sorted(set(ops) - set(order))
        if miss or unused:
            raise ConfigSchemaError(f"Block '{name}': missing={miss}, unused={unused}.")
        return self.derive_norm_position(order, name), order, ops

    def expand(self, name: str, spec: dict[str, Any], defs: Mapping[str, Any]) -> dict[str, Any]:
        """Compile a ``transformer_layer`` spec into a Section 9.3 block graph."""
        norm_pos, order, ops = self._validate_spec(name, spec)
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
                out_map["aux_loss"] = {
                    "from": f"{nn_id}.seq_aux_loss", "shape": [], "dtype": "floating",
                }
            if op in _RESIDUAL_OPS:
                r_in = {"left": res_src if is_pre else op_in, "right": f"{nn_id}.output"}
                nodes[f"res_{i}"], stream = {"type": "add", "inputs": r_in}, f"res_{i}.output"
            else:
                stream = f"{nn_id}.output"
        return {
            "norm_position": norm_pos, "inputs": b_in, "nodes": nodes,
            "outputs": {"tokens": {"from": stream, **tok}, **out_map},
        }
