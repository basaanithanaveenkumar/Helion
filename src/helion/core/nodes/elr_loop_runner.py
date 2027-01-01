"""ELR loop runner wrapping a shared GraphModule core with AdaLN loop control."""

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.kv_cache_context import get_active_kv_cache
from helion.core.nodes.elr_sublayer_modulator import ElrSublayerModulator
from helion.core.nodes.segment_checkpointer import SegmentCheckpointer
from helion.core.ports.port_spec import PortSpec
from helion.nn.layers.looping.adaptive_delta_update import AdaptiveDeltaUpdate
from helion.nn.layers.looping.entry_modulation import EntryModulation
from helion.nn.layers.looping.loop_conditioner import LoopConditioner


class ElrLoopRunner(nn.Module):
    """Runs a shared core block for ``k`` ELR loops with entry/delta conditioning."""

    def __init__(
        self,
        block: nn.Module,
        model_dim: int,
        num_loops: int,
        max_loops: int | None = None,
        d_cond: int = 256,
        low_rank: int = 256,
        truncated_bptt_steps: int | None = None,
        entry_shift: bool = False,
        loop1_scale: float = 1.0,
        route_replay: bool = False,
    ) -> None:
        """Initialize ELR conditioning layers around the shared ``block`` module."""
        super().__init__()
        k_max = num_loops if max_loops is None else max_loops
        if model_dim <= 0:
            raise ValueError(f"model_dim must be positive, got {model_dim}.")
        if d_cond <= 0:
            raise ValueError(f"d_cond must be positive, got {d_cond}.")
        if k_max < 1 or not (1 <= num_loops <= k_max):
            raise ValueError(f"Expected 1 <= num_loops <= max_loops ({k_max}), got {num_loops}.")
        if truncated_bptt_steps is not None and truncated_bptt_steps < 1:
            raise ValueError(
                f"truncated_bptt_steps must be >= 1 or None, got {truncated_bptt_steps}."
            )
        self.block = block
        self.model_dim = model_dim
        self.num_loops = num_loops
        self.max_loops = k_max
        self.d_cond = d_cond
        self.low_rank = low_rank
        self.route_replay = route_replay
        self.truncated_bptt_steps = truncated_bptt_steps
        self._diagnostics: Any = None
        self._block_is_staged = SegmentCheckpointer.can_checkpoint(block)
        self._moe_modules: list[Any] = [
            m for m in block.modules() if hasattr(m, "set_route_replay")
        ]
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
        """Validate ``loop_mode: elr`` metadata on a sequence entry."""
        if (lm := entry.get("loop_mode")) is None:
            return
        if loop_n is None or lm != "elr":
            raise ConfigSchemaError(f"{path}: 'loop_mode' requires 'loop' and value 'elr'.")
        ml, dc = entry.get("max_loops", loop_n), entry.get("d_cond", 256)
        lr = entry.get("low_rank", 256)
        if not isinstance(ml, int) or ml < loop_n:
            raise ConfigSchemaError(f"{path}: 'max_loops' must be int >= loop ({loop_n}).")
        if not isinstance(dc, int) or dc <= 0:
            raise ConfigSchemaError(f"{path}: 'd_cond' must be positive int.")
        if not isinstance(lr, int) or lr <= 0:
            raise ConfigSchemaError(f"{path}: 'low_rank' must be positive int.")
        if not isinstance(entry.get("entry_shift", False), bool):
            raise ConfigSchemaError(f"{path}: 'entry_shift' must be a bool.")
        if not isinstance(entry.get("route_replay", False), bool):
            raise ConfigSchemaError(f"{path}: 'route_replay' must be a bool.")
        scale = entry.get("loop1_scale", 1.0)
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or scale <= 0:
            raise ConfigSchemaError(f"{path}: 'loop1_scale' must be a positive number.")

    @classmethod
    def from_node_cfg(
        cls, block: nn.Module, cfg: Mapping[str, Any], loop_n: int | None
    ) -> "ElrLoopRunner":
        """Build an ``ElrLoopRunner`` from a validated graph node mapping."""
        return cls(
            block, int(cfg["elr_model_dim"]), int(loop_n or 1),
            cfg.get("max_loops"), int(cfg.get("d_cond", 256)), int(cfg.get("low_rank", 256)),
            entry_shift=bool(cfg.get("entry_shift", False)),
            loop1_scale=float(cfg.get("loop1_scale", 1.0)),
            route_replay=bool(cfg.get("route_replay", False)),
        )

    def _extract_aux_items(self, raw_out: Mapping[str, Any]) -> list[tuple[str, Tensor]]:
        """Extract floating-point scalar or ``aux_loss`` entries excluding ``primary_out``."""
        items: list[tuple[str, Tensor]] = []
        for key, val in raw_out.items():
            if key == self.primary_out or not isinstance(val, Tensor) or not val.is_floating_point():  # noqa: E501
                continue
            if val.ndim == 0 or "aux_loss" in key:
                items.append((key, val))
        return items

    def _accumulate_aux(
        self, aux_acc: dict[str, Tensor], raw_out: Mapping[str, Any]
    ) -> None:
        for key, val in self._extract_aux_items(raw_out):
            if key in aux_acc:
                aux_acc[key] = aux_acc[key] + val
            else:
                aux_acc[key] = val

    def _set_moe_mode(self, mode: str, scale: float = 1.0) -> None:
        for moe in self._moe_modules:
            moe.set_route_replay(mode, scale=scale)

    def _snapshot_routes(self) -> dict[int, tuple[Tensor, Tensor, Tensor, Tensor]]:
        snap: dict[int, tuple[Tensor, Tensor, Tensor, Tensor]] = {}
        for moe in self._moe_modules:
            if (route := moe.get_cached_route()) is not None:
                snap[id(moe)] = route
        return snap

    def _load_routes(self, routes: Mapping[int, tuple[Tensor, Tensor, Tensor, Tensor]]) -> None:
        for moe in self._moe_modules:
            moe.set_route_replay("replay", scale=1.0)
            moe.load_cached_route(routes.get(id(moe)))

    def _run_block_ckpt(
        self,
        z_i: Tensor,
        c_i: Tensor,
        base_kwargs: Mapping[str, Any],
        use_sublayer_cond: bool,
        aux_acc: dict[str, Tensor],
        replay_mode: str = "off",
        replay_scale: float = 1.0,
        replay_routes: Mapping[int, tuple[Tensor, Tensor, Tensor, Tensor]] | None = None,
        capture_extra: bool = True,
    ) -> tuple[Tensor, dict[str, Any]]:
        """Run one gradient-checkpointed block pass preserving aux, extra, and replay state."""
        aux_keys: list[str] = []
        extra_out: dict[str, Any] = {}

        def _run_block(z: Tensor, c: Tensor) -> Tensor | tuple[Tensor, ...]:
            iter_kw = {**base_kwargs, self.primary_in: z}
            if use_sublayer_cond:
                iter_kw["cond"] = c
            if self._block_is_staged:
                iter_kw["skip_segment_ckpt"] = True
            if replay_mode == "replay" and replay_routes is not None:
                self._load_routes(replay_routes)
            elif replay_mode == "record":
                self._set_moe_mode("record", scale=replay_scale)
            try:
                raw_res = self.block(**iter_kw)
                if replay_mode == "record" and replay_routes is not None and not replay_routes:
                    dict_routes = replay_routes
                    if isinstance(dict_routes, dict):
                        dict_routes.update(self._snapshot_routes())
            finally:
                if replay_mode != "off":
                    self._set_moe_mode("off", scale=1.0)
            raw_map = raw_res if isinstance(raw_res, Mapping) else {self.primary_out: raw_res}
            prim = raw_map[self.primary_out]
            aux_items = self._extract_aux_items(raw_map)
            if capture_extra:
                aux_set = {k for k, _ in aux_items}
                extra_out.clear()
                extra_out.update(
                    {k: v for k, v in raw_map.items() if k != self.primary_out and k not in aux_set}
                )
            if not aux_items:
                return prim
            aux_keys[:] = [k for k, _ in aux_items]
            return (prim, *(v for _, v in aux_items))

        ckpt_out = checkpoint(_run_block, z_i, c_i, use_reentrant=False)
        if isinstance(ckpt_out, tuple):
            candidate = ckpt_out[0]  # (B, T, D)
            ckpt_aux = dict(zip(aux_keys, ckpt_out[1:], strict=True))
            self._accumulate_aux(aux_acc, ckpt_aux)
        else:
            candidate = ckpt_out  # (B, T, D)
        return candidate, {**extra_out, self.primary_out: candidate}

    def _run_block_eager(
        self, z_i: Tensor, c_i: Tensor, base_kwargs: Mapping[str, Any],
        use_sublayer_cond: bool, aux_acc: dict[str, Tensor],
    ) -> tuple[Tensor, dict[str, Any]]:
        iter_kw = {**base_kwargs, self.primary_in: z_i}
        if use_sublayer_cond:
            iter_kw["cond"] = c_i
        raw = self.block(**iter_kw)
        raw_map = raw if isinstance(raw, Mapping) else {self.primary_out: raw}
        self._accumulate_aux(aux_acc, raw_map)
        return raw_map[self.primary_out], dict(raw_map)

    def _run_entry(
        self, state: Tensor, h_in: Tensor, cond: Tensor, loop_idx: int, use_ckpt: bool
    ) -> Tensor:
        """Compute loop-entry modulated input, checkpointing ``i >= 2`` when enabled."""
        if not use_ckpt or loop_idx == 1:
            s_tilde = state + h_in  # (B, T, D)
            return self.entry_modulation(s_tilde, h_in, cond, loop_idx=loop_idx)  # (B, T, D)

        def _entry_fn(st: Tensor, anchor: Tensor, c: Tensor) -> Tensor:
            s_t = st + anchor  # (B, T, D)
            return self.entry_modulation(s_t, anchor, c, loop_idx=loop_idx)  # (B, T, D)

        out = checkpoint(_entry_fn, state, h_in, cond, use_reentrant=False)
        assert isinstance(out, Tensor)
        return out  # (B, T, D)

    def _run_delta(
        self, state: Tensor, candidate: Tensor, h_in: Tensor, cond: Tensor,
        loop_idx: int, use_ckpt: bool,
    ) -> Tensor:
        """Apply adaptive delta state transition, checkpointing intermediates when enabled."""
        if not use_ckpt:
            s_tilde = state + h_in  # (B, T, D)
            return self.adaptive_delta(state, candidate, s_tilde, cond, loop_idx=loop_idx)  # (B, T, D)  # noqa: E501

        def _delta_fn(st: Tensor, cand: Tensor, anchor: Tensor, c: Tensor) -> Tensor:
            s_t = st + anchor  # (B, T, D)
            return self.adaptive_delta(st, cand, s_t, c, loop_idx=loop_idx)  # (B, T, D)

        out = checkpoint(_delta_fn, state, candidate, h_in, cond, use_reentrant=False)
        assert isinstance(out, Tensor)
        return out  # (B, T, D)

    def forward(
        self, *args: Any, num_loops: int | None = None, return_cond: bool = False, **kwargs: Any
    ) -> dict[str, Any] | tuple[dict[str, Any], Tensor]:
        """Run ``k`` ELR-conditioned iterations over ``self.block`` and return outputs."""
        k = self.num_loops if num_loops is None else num_loops
        if not (1 <= k <= self.max_loops):
            raise ValueError(f"Expected 1 <= num_loops <= {self.max_loops}, got {k}.")
        if args:
            kwargs = {self.primary_in: args[0], **kwargs}
        h_in: Tensor = kwargs[self.primary_in]  # (B, T, D)
        state = h_in  # (B, T, D)
        last_out: dict[str, Any] = {}
        aux_acc: dict[str, Tensor] = {}
        use_sublayer_cond = ElrSublayerModulator.is_modulated(self.block)
        last_cond: Tensor = self.loop_conditioner(1, k, self.max_loops)  # (1, 1, C)
        tbptt = self.truncated_bptt_steps
        use_replay = self.route_replay and bool(self._moe_modules) and k > 1
        block_ckpt = bool(getattr(self.block, "use_gradient_checkpointing", False))
        ckpt_wrappers = self.training and torch.is_grad_enabled() and block_ckpt
        # Dense staged blocks run single-level SegmentCheckpointer; MoE replay keeps outer ckpt.
        use_ckpt = ckpt_wrappers and (use_replay or not self._block_is_staged)
        recorded: dict[int, tuple[Tensor, Tensor, Tensor, Tensor]] = {}
        kv_cache = get_active_kv_cache()
        prev_loop = kv_cache.set_loop_idx(1) if kv_cache is not None else None
        # Step 1: iterate conditioned entry modulation -> shared block -> adaptive delta update.
        try:
            for loop_idx in range(1, k + 1):
                if kv_cache is not None:
                    kv_cache.set_loop_idx(loop_idx)
                c_i = self.loop_conditioner(loop_idx, k, self.max_loops)  # (1, 1, C)
                z_i = self._run_entry(state, h_in, c_i, loop_idx, ckpt_wrappers)  # (B, T, D)
                if use_replay and loop_idx == 1:
                    r_mode = "record"
                elif use_replay:
                    r_mode = "replay"
                else:
                    r_mode = "off"
                r_scale = float(k) if (self.training and r_mode == "record") else 1.0
                if use_ckpt:
                    candidate, last_out = self._run_block_ckpt(
                        z_i, c_i, kwargs, use_sublayer_cond, aux_acc,
                        replay_mode=r_mode, replay_scale=r_scale,
                        replay_routes=recorded if use_replay else None,
                        capture_extra=(loop_idx == k),
                    )
                else:
                    if r_mode == "record":
                        self._set_moe_mode("record", scale=r_scale)
                    elif r_mode == "replay":
                        self._load_routes(recorded)
                    candidate, last_out = self._run_block_eager(
                        z_i, c_i, kwargs, use_sublayer_cond, aux_acc
                    )
                    if r_mode == "record":
                        recorded = self._snapshot_routes()
                prev_state = state  # (B, T, D)
                state = self._run_delta(
                    state, candidate, h_in, c_i, loop_idx, ckpt_wrappers
                )  # (B, T, D)
                if self._diagnostics is not None:
                    self._diagnostics.record_loop_state(state, prev_state)
                if self.training and tbptt is not None and loop_idx <= k - tbptt:
                    state = state.detach()  # (B, T, D)
                last_cond = c_i
        finally:
            if self._moe_modules:
                self._set_moe_mode("off", scale=1.0)
            if kv_cache is not None and prev_loop is not None:
                kv_cache.set_loop_idx(prev_loop)
        # Step 2: return final state on primary port plus accumulated scalar aux losses.
        out = {**last_out, **aux_acc, self.primary_out: state}
        return (out, last_cond) if return_cond else out
