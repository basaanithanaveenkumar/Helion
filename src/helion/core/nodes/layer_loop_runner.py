"""Layer-level loop runner (Loopie, arXiv:2607.16051) reusing ELR conditioning layers."""

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.nodes.elr_sublayer_modulator import ElrSublayerModulator
from helion.core.ports.port_spec import PortSpec
from helion.nn.layers.looping.adaptive_delta_update import AdaptiveDeltaUpdate
from helion.nn.layers.looping.entry_modulation import EntryModulation
from helion.nn.layers.looping.loop_conditioner import LoopConditioner


class LayerLoopRunner(nn.Module):
    """Loops a single transformer layer ``k`` times before handing off to the next layer.

    Reuses ELR's ``LoopConditioner``, ``EntryModulation``, ``AdaptiveDeltaUpdate``, and
    ``ElrSublayerModulator`` directly without modifying any ELR module.
    """

    def __init__(
        self,
        block: nn.Module,
        model_dim: int,
        num_loops: int,
        max_loops: int | None = None,
        d_cond: int = 256,
        low_rank: int = 16,
        entry_shift: bool = False,
        loop1_scale: float = 1.0,
        use_gradient_checkpointing: bool = False,
    ) -> None:
        """Initialize per-layer loop conditioning and adaptive-delta state updates."""
        super().__init__()
        k_max = num_loops if max_loops is None else max_loops
        if model_dim <= 0:
            raise ValueError(f"model_dim must be positive, got {model_dim}.")
        if d_cond <= 0:
            raise ValueError(f"d_cond must be positive, got {d_cond}.")
        if k_max < 1 or not (1 <= num_loops <= k_max):
            raise ValueError(f"Expected 1 <= num_loops <= max_loops ({k_max}), got {num_loops}.")
        self.block = block
        self.model_dim = model_dim
        self.num_loops = num_loops
        self.max_loops = k_max
        self.d_cond = d_cond
        self.low_rank = low_rank
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.input_ports: tuple[PortSpec, ...] = tuple(getattr(block, "input_ports", ()))
        self.output_ports: tuple[PortSpec, ...] = tuple(getattr(block, "output_ports", ()))
        self.primary_in = self.input_ports[0].name if self.input_ports else "tokens"
        self.primary_out = self.output_ports[0].name if self.output_ports else "tokens"
        self.loop_conditioner = LoopConditioner(d_cond=d_cond, max_loops=k_max)
        self.entry_modulation = EntryModulation(
            model_dim=model_dim, d_cond=d_cond, loop1_scale=loop1_scale, use_shift=entry_shift
        )
        self.adaptive_delta = AdaptiveDeltaUpdate(model_dim=model_dim, d_cond=d_cond)
        ElrSublayerModulator.attach(self.block, model_dim, d_cond, low_rank)

    @staticmethod
    def validate_config(entry: Mapping[str, Any], loop_n: int | None, path: str) -> None:
        """Validate ``loop_mode: layer_loop`` metadata on a sequence entry."""
        if loop_n is None or entry.get("loop_mode") != "layer_loop":
            raise ConfigSchemaError(f"{path}: 'loop_mode: layer_loop' requires 'loop' >= 1.")
        ml, dc, lr = entry.get("max_loops", loop_n), entry.get("d_cond", 256), entry.get("low_rank", 16)  # noqa: E501
        if not isinstance(ml, int) or ml < loop_n:
            raise ConfigSchemaError(f"{path}: 'max_loops' must be int >= loop ({loop_n}).")
        if not isinstance(dc, int) or dc <= 0:
            raise ConfigSchemaError(f"{path}: 'd_cond' must be positive int.")
        if not isinstance(lr, int) or lr <= 0:
            raise ConfigSchemaError(f"{path}: 'low_rank' must be positive int.")
        if not isinstance(entry.get("entry_shift", False), bool):
            raise ConfigSchemaError(f"{path}: 'entry_shift' must be a bool.")
        scale = entry.get("loop1_scale", 1.0)
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or scale <= 0:
            raise ConfigSchemaError(f"{path}: 'loop1_scale' must be a positive number.")

    @classmethod
    def from_node_cfg(
        cls, block: nn.Module, cfg: Mapping[str, Any], loop_n: int | None
    ) -> "LayerLoopRunner":
        """Build a ``LayerLoopRunner`` from a validated graph node mapping."""
        return cls(
            block,
            int(cfg["elr_model_dim"]),
            int(loop_n or 1),
            cfg.get("max_loops"),
            int(cfg.get("d_cond", 256)),
            int(cfg.get("low_rank", 16)),
            entry_shift=bool(cfg.get("entry_shift", False)),
            loop1_scale=float(cfg.get("loop1_scale", 1.0)),
            use_gradient_checkpointing=bool(cfg.get("use_gradient_checkpointing", False)),
        )

    def _run_layer(self, z_i: Tensor, extra_kw: dict[str, Any], cond: Tensor) -> Any:
        call_kw = {**extra_kw, self.primary_in: z_i, "cond": cond}
        if self.use_gradient_checkpointing and self.training and torch.is_grad_enabled():
            keys, vals = tuple(call_kw.keys()), tuple(call_kw[k] for k in call_kw)
            return checkpoint(
                lambda *vs, ks=keys: self.block(**dict(zip(ks, vs, strict=True))),
                *vals,
                use_reentrant=False,
            )
        return self.block(**call_kw)

    def forward(self, *args: Any, num_loops: int | None = None, **inputs: Any) -> dict[str, Tensor]:
        """Run the wrapped single layer for ``k`` loops with ELR conditioning & adaptive delta."""
        env = dict(inputs)
        if args:
            env[self.primary_in] = args[0]
        h_in: Tensor = env[self.primary_in]  # (B, T, D)
        extra_kw = {k: v for k, v in env.items() if k != self.primary_in}
        k = self.num_loops if num_loops is None else int(num_loops)
        if not (1 <= k <= self.max_loops):
            raise ValueError(f"Expected 1 <= num_loops <= {self.max_loops}, got {k}.")
        # Step 1: initialize recurrent state to the layer input.
        state = h_in  # (B, T, D)
        aux_acc: dict[str, Tensor] = {}
        # Step 2: loop this single layer k times before passing output to the next layer.
        for loop_idx in range(1, k + 1):
            c_i = self.loop_conditioner(loop_idx, k, self.max_loops)  # (1, 1, C)
            s_tilde = state + h_in  # (B, T, D)
            z_i = self.entry_modulation(s_tilde, h_in, c_i, loop_idx=loop_idx)  # (B, T, D)
            raw = self._run_layer(z_i, extra_kw, c_i)
            candidate: Tensor = raw[self.primary_out] if isinstance(raw, Mapping) else raw  # (B, T, D)  # noqa: E501
            state = self.adaptive_delta(state, candidate, s_tilde, c_i, loop_idx=loop_idx)  # (B, T, D)  # noqa: E501
            if isinstance(raw, Mapping):
                for key, val in raw.items():
                    if key != self.primary_out and isinstance(val, Tensor):
                        aux_acc[key] = aux_acc[key] + val if key in aux_acc else val
        # Step 3: return updated state and loop-averaged auxiliary outputs (e.g., MoE aux_loss).
        out: dict[str, Tensor] = {self.primary_out: state}
        for key, total in aux_acc.items():
            out[key] = total / float(k)
        return out
