"""Single gradient-accumulated optimization step executor for Helion pretraining."""

import math
import random
import time
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from loguru import logger
from torch import Tensor
from torch.optim import Optimizer

from helion.evaluation.gradient_flow_probe import GradientFlowProbe
from helion.evaluation.loop_health_probe import LoopHealthProbe
from helion.losses.composite.loop_depth_weighted_loss import LoopDepthWeightedLoss
from helion.losses.composite.mean_loss import MeanLoss
from helion.losses.objectives.cross_entropy import CrossEntropyLoss
from helion.losses.objectives.fused_linear_cross_entropy import FusedLinearCrossEntropy
from helion.losses.objectives.fused_linear_mile_loss import FusedLinearMiLeLoss
from helion.losses.objectives.fused_mtp_loss import FusedMtpLoss
from helion.losses.objectives.mile_loss import MiLeLoss
from helion.losses.objectives.mtp_loss import MtpLoss
from helion.losses.regularizers.moe_balance_loss import MoeBalanceLoss
from helion.losses.regularizers.ponder_loss import PonderLoss
from helion.losses.regularizers.z_loss import ZLoss
from helion.training.engine.fp8_context import Fp8Context
from helion.training.engine.histogram_watcher import HistogramWatcher
from helion.training.engine.train_config import TrainConfig
from helion.training.schedules.warmup_cosine import WarmupCosine


def _shuffle_deterministic(items: list[Any], seed: int) -> None:
    """In-place Fisher-Yates shuffle seeded via SplitMix64 (zero MT19937 allocation)."""
    x = seed & 0xFFFFFFFFFFFFFFFF
    for i in range(len(items) - 1, 0, -1):
        x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        j = (z ^ (z >> 31)) % (i + 1)
        items[i], items[j] = items[j], items[i]


class StepRunner:
    """Runs one mixed-precision, gradient-accumulated training step with diagnostics."""

    def __init__(
        self, config: TrainConfig, model: nn.Module, optimizer: Optimizer,
        scheduler: WarmupCosine, device: torch.device, domain_names: dict[int, str],
        num_params: int, total_steps: int | None = None,
        histogram_watcher: HistogramWatcher | None = None,
    ) -> None:
        """Bind model, optimizer, schedule, losses, GradScaler, and health probes."""
        self.config, self.model, self.optimizer = config, model, optimizer
        self.scheduler, self.device, self.domain_names = scheduler, device, domain_names
        self.num_params, self.total_steps = num_params, total_steps if total_steps is not None else config.max_steps  # noqa: E501
        self.fp8_ctx = Fp8Context(enabled=config.use_fp8, recipe=config.fp8_recipe)
        self.scaler = torch.amp.GradScaler("cuda", enabled=config.precision == "fp16" and device.type == "cuda")  # noqa: E501
        mile_cfg = config.mile_loss
        self.ce_loss, self.mean_loss = CrossEntropyLoss(), MeanLoss()
        self.fused_ce = FusedLinearCrossEntropy()
        self.mile_loss: MiLeLoss | None = (
            MiLeLoss(
                gamma=mile_cfg.gamma,
                chunk_size=mile_cfg.chunk_size,
                detach_entropy=mile_cfg.detach_entropy,
                normalize_weights=mile_cfg.normalize_weights,
            )
            if mile_cfg.is_ntp_enabled()
            else None
        )
        self.fused_mile: FusedLinearMiLeLoss | None = (
            FusedLinearMiLeLoss(
                gamma=mile_cfg.gamma,
                chunk_size=mile_cfg.chunk_size,
                detach_entropy=mile_cfg.detach_entropy,
                normalize_weights=mile_cfg.normalize_weights,
            )
            if mile_cfg.is_ntp_enabled()
            else None
        )
        mtp_mile_kw = dict(
            use_mile=mile_cfg.is_mtp_enabled(),
            mile_gamma=mile_cfg.resolved_mtp_gamma(),
            mile_detach_entropy=mile_cfg.detach_entropy,
            mile_normalize_weights=mile_cfg.normalize_weights,
        )
        self.mtp_loss = MtpLoss(**mtp_mile_kw)
        self.fused_mtp_loss = FusedMtpLoss(chunk_size=mile_cfg.chunk_size, **mtp_mile_kw)
        ldw_cfg = config.loop_depth_loss_weight
        self.loop_depth_loss: LoopDepthWeightedLoss | None = (
            LoopDepthWeightedLoss(
                mode=ldw_cfg.mode,
                base_weight=ldw_cfg.base_weight,
                step_increment=ldw_cfg.step_increment,
                max_bonus=ldw_cfg.max_bonus,
                custom_weights=ldw_cfg.custom_weights,
                normalize_across_step=ldw_cfg.normalize_across_step,
            )
            if ldw_cfg.enabled
            else None
        )
        self.moe_loss, self.z_loss = MoeBalanceLoss(config.moe_aux_coeff), ZLoss(config.z_loss_coeff)  # noqa: E501
        self.ponder_loss = PonderLoss(config.ponder_prior_p, config.ponder_loss_coeff)
        self.grad_probe = GradientFlowProbe(strict=config.strict_grad_flow)
        self.histogram_watcher = histogram_watcher
        self._last_weight_norm = 1.0
        self._loop_rng, self.loop_probe = random.Random(config.seed), LoopHealthProbe()
        self._diag_modules: list[Any] = [
            m for m in model.modules() if hasattr(m, "collect_diagnostics")
        ]
        model_diag = getattr(model, "diagnostics", None)
        if (
            model_diag is not None
            and hasattr(model_diag, "collect_diagnostics")
            and model_diag not in self._diag_modules
        ):
            self._diag_modules.append(model_diag)
        self._phase2_started = False
        self._warn_if_k1_override_inactive()

    def _warn_k1_accum_one(self, max_loops: int, accum: int, frac: float) -> None:
        """Raise when ``k=1`` can never run; otherwise warn fractional overrides are no-ops."""
        choices = self.config.mixed_depth_loop_choices
        if choices is not None and 1 not in choices:
            raise ValueError(
                f"grad_accum_steps={accum} with mixed_depth_loop_choices={choices} "
                f"(excluding 1) and mixed_depth_k1_override_fraction={frac} would "
                f"never run k=1 (0% of steps). Set grad_accum_steps >= 2 or include 1 in "
                f"mixed_depth_loop_choices."
            )
        min_accum = max(2, math.ceil(1.0 / frac))
        logger.warning(
            "Looped training (max_loops={}) cannot mix k=1 and k>1 gradients within a step "
            "because grad_accum_steps={} (batch_size={}). mixed_depth_k1_override_fraction={} "
            "has 0 effect when grad_accum_steps=1 (it does NOT run k=1 on {:.0%} of steps). "
            "Increase grad_accum_steps >= {} for per-step mixing.",
            max_loops,
            accum,
            self.config.batch_size,
            frac,
            frac,
            min_accum,
        )

    def _warn_if_k1_override_inactive(self) -> None:
        """Warn when within-step k=1 + k>1 gradient mixing cannot run every step."""
        if not self.config.use_mixed_depth_loops or self.config.fixed_num_loops is not None:
            return
        max_loops = int(getattr(self.model, "max_loops", 0))
        if max_loops <= 1:
            return
        if (
            self.config.mixed_depth_mode == "warmup_then_sample"
            and self.config.mixed_depth_warmup_fraction >= 1.0
        ):
            return
        frac = float(self.config.mixed_depth_k1_override_fraction)
        accum = int(self.config.grad_accum_steps)
        req = self.config.ensure_these_k_everystep
        if req:
            valid_req = [int(k) for k in req if int(k) <= max_loops]
            if len(valid_req) < len(req):
                logger.warning(
                    "ensure_these_k_everystep={} exceeds model max_loops={}; using {}.",
                    req,
                    max_loops,
                    valid_req,
                )
            if valid_req and accum >= 2 and 1 in valid_req:
                if accum < len(valid_req):
                    logger.warning(
                        "ensure_these_k_everystep={} exceeds grad_accum_steps={}; "
                        "required depths are distributed equally across steps via a "
                        "shuffled bag (not all in a single step).",
                        valid_req,
                        accum,
                    )
                if frac > 0.0:
                    logger.warning(
                        "Both ensure_these_k_everystep={} and "
                        "mixed_depth_k1_override_fraction={} are set with grad_accum_steps={}; "
                        "ensure_these_k_everystep takes precedence and "
                        "mixed_depth_k1_override_fraction is ignored.",
                        valid_req,
                        frac,
                        accum,
                    )
                return
            if valid_req and accum < 2:
                logger.warning(
                    "ensure_these_k_everystep={} cannot fit in full with "
                    "grad_accum_steps={}; only 0 slot(s) will be forced per step.",
                    valid_req,
                    accum,
                )
        choices = self.config.mixed_depth_loop_choices
        if accum <= 1 and frac < 1.0 and choices is not None and 1 not in choices:
            self._warn_k1_accum_one(max_loops, accum, frac)
        if frac <= 0.0:
            logger.warning(
                "Looped training (max_loops={}) has mixed_depth_k1_override_fraction=0.0; "
                "k=1 and k>1 gradients will NOT be mixed within a step (risks k=1 accuracy drop).",
                max_loops,
            )
            return
        if accum <= 1 and frac < 1.0:
            self._warn_k1_accum_one(max_loops, accum, frac)
            return
        quota = accum * frac
        if 0.0 < frac < 1.0 and quota < 1.0:
            every_n = math.ceil(1.0 / quota)
            logger.warning(
                "Looped training (max_loops={}) has grad_accum_steps={} * "
                "mixed_depth_k1_override_fraction={} = {:.2f} < 1.0; k=1 override will fire "
                "roughly every {} steps instead of every step. Increase grad_accum_steps >= {} "
                "for every-step mixing.",
                max_loops,
                accum,
                frac,
                quota,
                every_n,
                math.ceil(1.0 / frac),
            )

    def _is_k1_warmup_step(self, step: int) -> bool:
        """Return True when ``step`` is strictly in the ``k = 1`` warmup phase."""
        if self.config.mixed_depth_mode == "phase_marker":
            marker = Path(self.config.train_cache_dir) / "phase1.done"
            return not self._phase2_started and not marker.is_file()
        if self.config.mixed_depth_mode == "uniform":
            return False
        if self.config.mixed_depth_mode == "alternating":
            return (((step - 1) // self.config.mixed_depth_phase_steps) % 2) == 0
        if self.config.mixed_depth_warmup_steps is not None:
            return step <= float(self.config.mixed_depth_warmup_steps)
        if self.config.mixed_depth_warmup_fraction >= 1.0:
            return True
        if self.total_steps is not None:
            return step <= self.total_steps * self.config.mixed_depth_warmup_fraction
        return False

    def _select_num_loops(self, step: int) -> int | None:
        """Return active loop depth for mixed-depth training, or None when disabled."""
        if self.config.fixed_num_loops is not None and hasattr(self.model, "max_loops"):
            return int(self.config.fixed_num_loops)
        if not self.config.use_mixed_depth_loops or not hasattr(self.model, "max_loops"):
            return None
        warmup_end: float = 0.0
        if self.config.mixed_depth_mode == "phase_marker":
            if not self._phase2_started:
                marker = Path(self.config.train_cache_dir) / "phase1.done"
                if not marker.is_file():
                    return 1
                self._phase2_started = True
                logger.info(
                    "Detected '{}' at step {}; switching loop schedule from k=1 to k=1..{}.",
                    marker,
                    step,
                    int(self.model.max_loops),
                )
        elif self.config.mixed_depth_warmup_steps is not None:
            warmup_end = float(self.config.mixed_depth_warmup_steps)
        elif self.total_steps is not None and self.config.mixed_depth_mode != "uniform":
            warmup_end = self.total_steps * self.config.mixed_depth_warmup_fraction
        if self._is_k1_warmup_step(step):
            return 1
        k_max, p1 = int(self.model.max_loops), self.config.mixed_depth_k1_prob
        if self.config.mixed_depth_stage_steps > 0 and self.config.mixed_depth_mode == "warmup_then_sample":  # noqa: E501
            stage_idx = max(0, int(step - warmup_end - 1) // self.config.mixed_depth_stage_steps)
            k_max = min(k_max, 2 + stage_idx)
        if self.config.mixed_depth_loop_choices is not None:
            choices = [int(c) for c in self.config.mixed_depth_loop_choices if int(c) <= k_max]
            if not choices:
                raise ValueError(
                    f"No mixed_depth_loop_choices={self.config.mixed_depth_loop_choices} "
                    f"fit within model max_loops={k_max}."
                )
            non_one = [c for c in choices if c != 1]
            if p1 is not None and 1 in choices and non_one:
                return 1 if self._loop_rng.random() < p1 else self._loop_rng.choice(non_one)
            return self._loop_rng.choice(choices)
        if p1 is not None and k_max > 1:
            return 1 if self._loop_rng.random() < p1 else self._loop_rng.randint(2, k_max)
        return self._loop_rng.randint(1, k_max)

    def _autocast(self) -> Any:
        if self.device.type == "cuda" and self.config.precision in ("bf16", "fp16"):
            dtype = torch.bfloat16 if self.config.precision == "bf16" else torch.float16
            return torch.autocast(device_type="cuda", dtype=dtype)
        if self.device.type == "cpu" and self.config.precision == "bf16":
            return torch.autocast(device_type="cpu", dtype=torch.bfloat16)
        return nullcontext()

    def _valid_count(self, batch: dict[str, Tensor]) -> float:
        valid = (batch["labels"] != -100).float()
        mask = batch.get("loss_mask")
        return float((valid * mask.to(valid) if mask is not None else valid).sum().item())

    def _resolve_depth_weights(
        self, micro_loops: list[int | None], token_weights: list[float]
    ) -> tuple[list[float], dict[str, float]]:
        """Compute per-microbatch loop-depth weights and step diagnostic scalars."""
        if self.loop_depth_loss is None or any(k is None for k in micro_loops):
            return [1.0] * len(micro_loops), {}
        depths = [int(k) for k in micro_loops if k is not None]
        k_max = int(getattr(self.model, "max_loops", max(depths)))
        depth_weights = self.loop_depth_loss.compute_weights(
            depths, k_max=k_max, sample_weights=token_weights
        )
        mean_w = sum(tw * dw for tw, dw in zip(token_weights, depth_weights, strict=True))
        return depth_weights, {
            "loop_depth_loss_weight": mean_w,
            "loop_depth_loss_weight_max": max(depth_weights),
        }

    def _micro_step(
        self,
        batch: dict[str, Tensor],
        micro_weight: float,
        num_loops: int | None = None,
        depth_weight: float = 1.0,
    ) -> dict[str, Any]:
        non_blocking = self.device.type == "cuda"
        input_ids = batch["input_ids"].to(self.device, non_blocking=non_blocking)
        labels = batch["labels"].to(self.device, non_blocking=non_blocking)
        mask = (
            batch["loss_mask"].to(self.device, non_blocking=non_blocking)
            if "loss_mask" in batch
            else None
        )
        valid = (labels != -100).float() if mask is None else (labels != -100).float() * mask
        mtp_offsets, z_val, logits = None, None, None
        mile_l_t: Tensor | None = None
        mile_ent_t: Tensor | None = None
        mile_wt_t: Tensor | None = None
        scale_aux = self.config.loop_depth_loss_weight.scale_aux_losses
        scale_mtp = self.config.loop_depth_loss_weight.scale_mtp_loss
        use_fused = self.config.fused_linear_ce and hasattr(self.model, "lm_head")
        with self._autocast(), self.fp8_ctx:
            fwd_kw: dict[str, Any] = {}
            if num_loops is not None:
                fwd_kw["num_loops"] = num_loops
            if use_fused:
                fwd_kw["return_hidden"] = True
            out = self.model(input_ids, **fwd_kw)
            if use_fused and out.get("hidden_states") is not None:
                if self.fused_mile is not None:
                    ce_out = self.fused_mile(
                        out["hidden_states"],
                        self.model.lm_head.weight,
                        labels,
                        loss_mask=mask,
                        z_loss_coeff=self.config.z_loss_coeff,
                    )
                    mile_l_t = ce_out["loss"].detach().float()
                    mile_ent_t = ce_out["entropy_mean"].detach().float()
                    mile_wt_t = ce_out["weight_mean"].detach().float()
                else:
                    ce_out = self.fused_ce(
                        out["hidden_states"],
                        self.model.lm_head.weight,
                        labels,
                        loss_mask=mask,
                        z_loss_coeff=self.config.z_loss_coeff,
                    )
                total_loss = ce_out["loss"]
                if depth_weight != 1.0 and not scale_aux:
                    total_loss = total_loss * depth_weight
                if self.config.z_loss_coeff > 0.0:
                    z_val = ce_out["z_loss"]
                    total_loss = total_loss + z_val
            else:
                logits = out["logits"]
                if self.mile_loss is not None:
                    ce_out = self.mile_loss(logits, labels, loss_mask=mask)
                    mile_l_t = ce_out["loss"].detach().float()
                    mile_ent_t = ce_out["entropy_mean"].detach().float()
                    mile_wt_t = ce_out["weight_mean"].detach().float()
                else:
                    ce_out = self.ce_loss(logits, labels, loss_mask=mask)
                total_loss = ce_out["loss"]
                if depth_weight != 1.0 and not scale_aux:
                    total_loss = total_loss * depth_weight
                if self.config.z_loss_coeff > 0.0:
                    z_val = self.z_loss(logits, labels=labels, loss_mask=mask)["loss"]
                    total_loss = total_loss + z_val
            unscaled_mtp: Tensor | None = None
            if out.get("mtp_logits") is not None:
                mtp_res = self.mtp_loss(out["mtp_logits"], labels, loss_mask=mask)
                mtp_offsets = mtp_res["per_offset_loss"]
                mtp_term = mtp_res["loss"]
                if depth_weight != 1.0 and scale_aux and not scale_mtp:
                    unscaled_mtp = mtp_term
                else:
                    if depth_weight != 1.0 and not scale_aux and scale_mtp:
                        mtp_term = mtp_term * depth_weight
                    total_loss = total_loss + mtp_term
                if mile_l_t is None and mtp_res.get("mile_raw_loss") is not None:
                    mile_l_t = mtp_res["mile_raw_loss"].detach().float()
                    mile_ent_t = mtp_res["mile_entropy_mean"].detach().float()
                    mile_wt_t = mtp_res["mile_weight_mean"].detach().float()
            elif out.get("mtp_hidden_states") is not None and hasattr(self.model, "lm_head"):
                mtp_coeff = (
                    self.config.mtp.loss_coeff
                    if self.config.mtp is not None
                    else self.config.mtp_loss_coeff
                )
                raw_lm_w = self.model.lm_head.weight
                assert isinstance(raw_lm_w, Tensor)
                mtp_grad_ctx = torch.no_grad() if mtp_coeff == 0.0 else nullcontext()
                with mtp_grad_ctx:
                    mtp_res = self.fused_mtp_loss(
                        out["mtp_hidden_states"],
                        raw_lm_w,
                        labels,
                        loss_mask=mask,
                        coeff=mtp_coeff,
                        use_fused=use_fused,
                    )
                mtp_offsets = {k: v.detach() for k, v in mtp_res["per_offset_loss"].items()}
                if mtp_coeff > 0.0:
                    mtp_term = mtp_res["loss"]
                    if depth_weight != 1.0 and scale_aux and not scale_mtp:
                        unscaled_mtp = mtp_term
                    else:
                        if depth_weight != 1.0 and not scale_aux and scale_mtp:
                            mtp_term = mtp_term * depth_weight
                        total_loss = total_loss + mtp_term
                if mile_l_t is None and mtp_res.get("mile_raw_loss") is not None:
                    mile_l_t = mtp_res["mile_raw_loss"].detach().float()
                    mile_ent_t = mtp_res["mile_entropy_mean"].detach().float()
                    mile_wt_t = mtp_res["mile_weight_mean"].detach().float()
            aux_moe = out.get("aux_losses", {}).get("moe_balance")
            if aux_moe is None and "aux_loss" in out:
                aux_moe = self.mean_loss(out["aux_loss"])["loss"]
            if aux_moe is not None and "core_aux_loss" in out:
                aux_moe = aux_moe + self.mean_loss(out["core_aux_loss"])["loss"]
            if out.get("mtp_aux_loss") is not None:
                mtp_aux = out["mtp_aux_loss"]
                aux_moe = mtp_aux if aux_moe is None else aux_moe + mtp_aux
            if aux_moe is not None and self.config.moe_aux_coeff > 0.0:
                total_loss = total_loss + self.moe_loss(aux_moe)["loss"]
            if out.get("halting_probs") is not None and self.config.ponder_loss_coeff > 0.0:
                total_loss = total_loss + self.ponder_loss(out["halting_probs"], valid)["loss"]
            if depth_weight != 1.0 and scale_aux:
                total_loss = total_loss * depth_weight
            if unscaled_mtp is not None:
                total_loss = total_loss + unscaled_mtp
        self.scaler.scale(total_loss * micro_weight).backward()
        if (mtp_mod := getattr(self.model, "deepseek_mtp", None)) is not None and hasattr(
            mtp_mod, "last_aux_loss"
        ):
            mtp_mod.last_aux_loss = None
        # Fuse all per-microbatch scalar syncs into a single device-to-host transfer.
        err_known = logits is not None or ce_out.get("num_errors") is not None
        if logits is not None:
            n_err_t = ((logits.detach().argmax(dim=-1) != labels) & (valid > 0)).sum()
        elif err_known:
            n_err_t = ce_out["num_errors"]
        else:  # cut-cross-entropy never materialises logits, so the count is unavailable
            n_err_t = total_loss.new_zeros(())
        z_t = z_val.detach().float() if z_val is not None else total_loss.new_zeros(())
        bytes_t = (
            batch["num_bytes"].sum().float() if "num_bytes" in batch else total_loss.new_zeros(())
        )
        packed_items = [
            total_loss.detach().float(),
            z_t,
            ce_out["per_token_loss"].detach().sum().float(),
            valid.sum().float(),
            n_err_t.float(),
            bytes_t.to(device=total_loss.device, dtype=torch.float32),
        ]
        has_mile = mile_l_t is not None and mile_ent_t is not None and mile_wt_t is not None
        if has_mile:
            assert mile_l_t is not None and mile_ent_t is not None and mile_wt_t is not None
            packed_items.extend([mile_l_t, mile_ent_t, mile_wt_t])
        diag = out.get("diagnostics") or getattr(self.model, "last_diagnostics", {})
        has_aux_moe = aux_moe is not None and (
            "aux_loss" in out
            or "core_aux_loss" in out
            or out.get("mtp_aux_loss") is not None
            or bool(diag.get("expert_load"))
        )
        if has_aux_moe:
            assert aux_moe is not None
            packed_items.append(aux_moe.detach().float())
        packed = torch.stack(packed_items)
        # Keep all scalars and per-token tensors on device; _merge_micro_records syncs once/step.
        return {
            "weight": micro_weight, "packed": packed, "total_loss": total_loss.detach().float(),
            "has_mile": has_mile, "has_aux_moe": has_aux_moe, "num_loops": num_loops,
            "per_token_loss": ce_out["per_token_loss"].detach(),
            "loss_mask": valid.detach(), "errors_known": err_known, "mtp": mtp_offsets,
            "diag": diag,
            "domain_id": batch["domain_id"].detach() if "domain_id" in batch else None,
        }

    def _merge_micro_records(
        self, records: list[dict[str, Any]], step: int = 1
    ) -> dict[str, Any]:
        # Single scalar D2H sync for all microbatches after optimizer.step() (tensors below).
        max_packed = max(int(r["packed"].numel()) for r in records)
        packed_rows = [
            r["packed"]
            if int(r["packed"].numel()) == max_packed
            else torch.nn.functional.pad(r["packed"], (0, max_packed - int(r["packed"].numel())))
            for r in records
        ]
        rows = torch.stack(packed_rows, dim=0).cpu().tolist()
        weights = [float(r["weight"]) for r in records]
        total_tok = sum(row[3] for row in rows)
        total_nll = sum(row[2] for row in rows)
        dom_list = [r["domain_id"] for r in records if r["domain_id"] is not None]
        per_loop_nll: dict[int, tuple[float, float]] = {}
        for row, r in zip(rows, records, strict=True):
            raw_k = r.get("num_loops")
            if raw_k is None:
                continue
            k_int = int(raw_k)
            prev_nll, prev_tok = per_loop_nll.get(k_int, (0.0, 0.0))
            per_loop_nll[k_int] = (prev_nll + float(row[2]), prev_tok + float(row[3]))
        aux_pairs = [
            (float(row[9 if r.get("has_mile") else 6]), w)
            for row, r, w in zip(rows, records, weights, strict=True)
            if r.get("has_aux_moe")
        ]
        aux_w_sum = sum(w for _, w in aux_pairs)
        moe_aux_loss = (
            sum(val * w for val, w in aux_pairs) / aux_w_sum
            if aux_pairs and aux_w_sum > 0.0
            else None
        )
        mtp_acc: dict[int, list[float]] = {}
        mtp_by_loop_acc: dict[int, list[float]] = {}
        mtp_entries = [
            (r_idx, int(k), v.detach().float())
            for r_idx, r in enumerate(records)
            for k, v in (r["mtp"] or {}).items()
        ]
        if mtp_entries:
            # One stacked host sync for all MTP offset losses across the optimizer step.
            mtp_vals = torch.stack([t for _, _, t in mtp_entries]).cpu().tolist()
            per_rec_mtp: dict[int, list[float]] = {}
            for (r_idx, k, _), val in zip(mtp_entries, mtp_vals, strict=True):
                fval = float(val)
                mtp_acc.setdefault(k, []).append(fval)
                per_rec_mtp.setdefault(r_idx, []).append(fval)
            for r_idx, vals in per_rec_mtp.items():
                raw_k = records[r_idx].get("num_loops")
                if raw_k is not None and vals:
                    mtp_by_loop_acc.setdefault(int(raw_k), []).append(sum(vals) / len(vals))
        per_loop_mtp_loss = {k: sum(vs) / len(vs) for k, vs in sorted(mtp_by_loop_acc.items())}
        last_d = records[-1]["diag"]
        diag_due = self._is_diag_step(step)
        merged: dict[str, Any] = {
            "loss": sum(row[0] * w for row, w in zip(rows, weights, strict=True)),
            "z_loss": sum(row[1] * w for row, w in zip(rows, weights, strict=True)),
            "main_loss": total_nll / max(total_tok, 1.0), "total_nll": total_nll,
            "num_tokens": total_tok,
            "num_errors": sum(int(row[4]) for row in rows) if all(r["errors_known"] for r in records) else None,  # noqa: E501
            "num_bytes": sum(row[5] for row in rows),
            "per_token_loss": torch.cat([r["per_token_loss"] for r in records], dim=0).cpu(),
            "loss_mask": torch.cat([r["loss_mask"] for r in records], dim=0).cpu(),
            "domain_id": torch.cat(dom_list, dim=0).cpu() if dom_list else None,
            "mtp_per_offset_loss": {k: sum(vs) / len(vs) for k, vs in mtp_acc.items()} or None,
            "per_loop_nll": per_loop_nll,
            "per_loop_mtp_loss": per_loop_mtp_loss,
            "moe_aux_loss": moe_aux_loss,
            "attention_logit_max": (
                self._agg_layer_scalars(records, "attention_logit_max", max) if diag_due else None
            ),
            "act_rms": (
                self._agg_layer_scalars(records, "act_rms", lambda xs: sum(xs) / len(xs))
                if diag_due
                else None
            ),
            "act_max_over_rms": (
                self._agg_layer_scalars(records, "act_max_over_rms", max) if diag_due else None
            ),
            "expert_load": self._agg_expert_loads(records),
            "last_attn": last_d.get("last_attention_weights"),
            "expected_loop_depth": self._avg_optional_scalar(records, "expected_loop_depth"),
            "loop_act_rms": (
                [v for r in records for v in (r["diag"].get("loop_act_rms") or ())] or None
            ),
            "loop_state_delta_norm": (
                [v for r in records for v in (r["diag"].get("loop_state_delta_norm") or ())] or None
            ),
        }
        if all(r.get("has_mile") for r in records):
            merged["mile_loss"] = sum(row[6] * w for row, w in zip(rows, weights, strict=True))
            merged["mile_entropy_mean"] = sum(
                row[7] * w for row, w in zip(rows, weights, strict=True)
            )
            merged["mile_weight_mean"] = sum(
                row[8] * w for row, w in zip(rows, weights, strict=True)
            )
        return merged

    @staticmethod
    def _is_diag_step(step: int) -> bool:
        """Return True on steps whose per-layer diagnostics are actually read (1, then 250s)."""
        return step == 1 or step % 250 == 0

    def _set_diagnostics(self, enabled: bool) -> None:
        """Toggle fp32 activation/loop statistics on every module that exposes the switch."""
        for module in self._diag_modules:
            module.collect_diagnostics = enabled

    def _avg_optional_scalar(self, records: list[dict[str, Any]], key: str) -> float | None:
        vals = [float(v.detach().item()) if isinstance(v, Tensor) else float(v) for r in records if (v := r["diag"].get(key)) is not None]  # noqa: E501
        return (sum(vals) / len(vals)) if vals else None

    def _agg_layer_scalars(
        self, records: list[dict[str, Any]], key: str, reducer: Callable[[list[float]], float]
    ) -> list[float] | None:
        seqs = [r["diag"].get(key) for r in records if r["diag"].get(key)]
        if not seqs:
            return None
        n = min(len(s) for s in seqs)
        if n == 0:
            return None
        return [reducer([float(s[i].detach().item()) for s in seqs]) for i in range(n)]

    def _agg_expert_loads(self, records: list[dict[str, Any]]) -> list[Tensor]:
        seqs = [r["diag"].get("expert_load") for r in records if r["diag"].get("expert_load")]
        if not seqs:
            return []
        n = min(len(s) for s in seqs)
        if n == 0:
            return []
        return [torch.stack([s[i].detach().float() for s in seqs]).mean(dim=0) for i in range(n)]

    def _optimizer_step(
        self, step: int, inspect_grads: bool | None, active_loops: int | None = None
    ) -> tuple[dict[str, Any], float, float, float]:
        if self.scaler.is_enabled():
            self.scaler.unscale_(self.optimizer)
        probe = (step == 1) if inspect_grads is None else inspect_grads
        probe_res = self.grad_probe.inspect(self.model, active_loops=active_loops) if probe else {}
        if self.histogram_watcher is not None and self.histogram_watcher.should_log(step):
            self.histogram_watcher.capture_pre_clip(self.model)
        clip = self.config.grad_clip_norm if self.config.grad_clip_norm > 0 else float("inf")
        g_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip).item())
        if step == 1 or step % 250 == 0:
            params = [p.detach() for p in self.model.parameters()]
            norms = torch._foreach_norm(params, 2.0) if params else []
            w_norm = float(torch.stack([n.float() for n in norms]).norm().item()) if norms else 0.0
            self._last_weight_norm = max(w_norm, 1e-12)
        self.scaler.step(self.optimizer), self.scaler.update()
        if self.histogram_watcher is not None and self.histogram_watcher.should_log(step):
            self.histogram_watcher.capture_post_step(self.model)
        return probe_res, g_norm, min(g_norm, clip), self._last_weight_norm

    def _lr_multiplier(self, step: int, num_loops: int | None) -> float:
        """Return depth-based and phase-rewarmup LR scaling factor for ``step``."""
        scale = 1.0
        if num_loops is not None and num_loops > 1:
            if self.config.depth_lr_scaling == "inv_sqrt_k":
                scale *= 1.0 / math.sqrt(float(num_loops))
            elif self.config.depth_lr_scaling == "inv_k":
                scale *= 1.0 / float(num_loops)
        rw = self.config.phase_rewarmup_steps
        if rw > 0 and self.config.mixed_depth_mode == "alternating":
            phase_len = self.config.mixed_depth_phase_steps
            phase = ((step - 1) // phase_len) % 2
            pos = (step - 1) % phase_len
            if phase == 1 and pos < rw:
                s0 = self.config.phase_rewarmup_start_scale
                scale *= s0 + (1.0 - s0) * (float(pos + 1) / float(rw))
        return scale

    def _draw_shuffled_bag(
        self, salt: int, items: list[int], start: int, count: int
    ) -> list[int]:
        """Draw ``count`` depths from deterministic shuffled bags over ``items``."""
        if not items or count <= 0:
            return []
        m = len(items)
        base = ((self.config.seed + 1) * 0x9E3779B97F4A7C15 ^ salt) & 0xFFFFFFFFFFFFFFFF
        last_idx = -1
        bag: list[int] = []
        out: list[int] = []
        for offset_i in range(count):
            bag_idx, pos = divmod(start + offset_i, m)
            if bag_idx != last_idx:
                bag = list(items)
                _shuffle_deterministic(bag, base + bag_idx)
                last_idx = bag_idx
            out.append(bag[pos])
        return out

    def _step_microbatch_plan(
        self, step: int, num_micro: int, sampled_k: int | None
    ) -> list[int | None]:
        """Compute loop depth for every microbatch in ``step`` (once per optimizer step).

        Draws from deterministic shuffled bags so every depth is equally sampled, intermixed
        across all slots, and decorrelated from periodic domain streams.
        """
        if self.config.fixed_num_loops is not None or sampled_k is None or num_micro < 1:
            return [sampled_k] * num_micro
        # Keep every microbatch strictly at k=1 during warmup/phase-1 even with ensure_these_k.
        if sampled_k == 1 and self._is_k1_warmup_step(step):
            return [1] * num_micro
        required = self.config.ensure_these_k_everystep
        if required:
            k_max = int(getattr(self.model, "max_loops", sampled_k))
            valid_req = [int(k) for k in required if int(k) <= k_max]
            if valid_req and num_micro >= 2:
                step_seed = ((self.config.seed + 1) * 0x9E3779B97F4A7C15 ^ 0x33333333) + step
                valid_choices = [
                    int(c) for c in (self.config.mixed_depth_loop_choices or ()) if int(c) <= k_max
                ]
                use_bag = len(valid_req) >= 2 and (
                    len(valid_req) >= num_micro
                    or (bool(valid_choices) and set(valid_req) == set(valid_choices))
                )
                if use_bag:
                    drawn = self._draw_shuffled_bag(
                        0x11111111, valid_req, (step - 1) * num_micro, num_micro
                    )
                    plan: list[int | None] = list(drawn)
                    if num_micro > len(valid_req):
                        _shuffle_deterministic(plan, step_seed)
                    return plan
                rem = num_micro - len(valid_req)
                if valid_choices and rem > 0:
                    extra: list[int | None] = list(
                        self._draw_shuffled_bag(0x22222222, valid_choices, (step - 1) * rem, rem)
                    )
                else:
                    extra = [sampled_k] * rem
                plan = list(valid_req) + extra
                _shuffle_deterministic(plan, step_seed)
                return plan
        frac = self.config.mixed_depth_k1_override_fraction
        if sampled_k == 1 or frac <= 0.0:
            return [sampled_k] * num_micro
        if frac >= 1.0:
            return [1] * num_micro
        quota = num_micro * frac
        n_override = int(step * quota + 1e-9) - int((step - 1) * quota + 1e-9)
        n_override = min(num_micro - 1, n_override)
        if n_override <= 0:
            return [sampled_k] * num_micro
        offset = int((step - 1) * quota + 1e-9) % num_micro
        return [
            1 if ((i - offset) % num_micro) < n_override else sampled_k
            for i in range(num_micro)
        ]

    def _microbatch_loops(
        self, step: int, micro_idx: int, num_micro: int, sampled_k: int | None
    ) -> int | None:
        """Return loop depth for ``micro_idx`` in ``step`` from ``_step_microbatch_plan``."""
        return self._step_microbatch_plan(step, num_micro, sampled_k)[micro_idx]

    def run_step(
        self, step: int, next_batch_fn: Callable[[], dict[str, Tensor]],
        data_wait_seconds: float | Callable[[], float] = 0.0, inspect_grads: bool | None = None,
    ) -> tuple[float, dict[str, Any], dict[str, Any], Tensor | None]:
        """Run one optimizer step and return ``(loss, batch_outputs, grad_probe, attn_weights)``."""
        t0, num_loops = time.perf_counter(), self._select_num_loops(step)
        if self.histogram_watcher is not None:
            self.histogram_watcher.set_active(self.histogram_watcher.should_log(step))
        self.model.train()
        self._set_diagnostics(self._is_diag_step(step))
        self.optimizer.zero_grad(set_to_none=True)
        lr = self.scheduler.step(self.optimizer, step - 1)
        lr_mult = self._lr_multiplier(step, num_loops)
        if lr_mult != 1.0:
            for group in self.optimizer.param_groups:
                group["lr"] *= lr_mult
            lr *= lr_mult
        batches, wait_total = [], 0.0
        for _ in range(self.config.grad_accum_steps):
            batches.append(next_batch_fn())
            wait_total += data_wait_seconds() if callable(data_wait_seconds) else 0.0
        # Weight micro-batches by valid token share so unequal masks match a single full batch.
        counts = [self._valid_count(b) for b in batches]
        weights = [c / sum(counts) if sum(counts) > 0 else 1.0 / len(batches) for c in counts]
        micro_loops = self._step_microbatch_plan(step, len(batches), num_loops)
        depth_weights, depth_stats = self._resolve_depth_weights(micro_loops, weights)
        records = [
            self._micro_step(b, w, k, dw)
            for b, w, k, dw in zip(batches, weights, micro_loops, depth_weights, strict=True)
        ]
        wait_total = wait_total if callable(data_wait_seconds) else float(data_wait_seconds)
        probe_res, grad_norm, eff_norm, weight_norm = self._optimizer_step(
            step, inspect_grads, active_loops=num_loops
        )
        merged = self._merge_micro_records(records, step=step)
        loop_stats = self.loop_probe.inspect(self.model, merged) if merged.get("loop_act_rms") else {}  # noqa: E501
        if num_loops is not None:
            executed = [float(k) for k in micro_loops if k is not None]
            loop_stats["active_loops"] = sum(executed) / len(executed) if executed else float(num_loops)  # noqa: E501
        update_fn = getattr(self.model, "update_router_biases", None)
        if merged["expert_load"] and self.config.router_bias_rate > 0.0 and callable(update_fn):
            update_fn(merged["expert_load"], self.config.router_bias_rate)
        batch_outputs: dict[str, Any] = {
            **merged, **loop_stats, **depth_stats, "domain_names": self.domain_names,
            "grad_norm": grad_norm, "update_norm": lr * eff_norm, "weight_norm": weight_norm,
            "lr": lr, "step_time_seconds": max(1e-9, time.perf_counter() - t0),
            "data_wait_seconds": wait_total, "num_active_params": self.num_params,
            "num_samples": int(merged["loss_mask"].shape[0]),
        }
        return merged["loss"], batch_outputs, probe_res, merged["last_attn"]
