"""Held-out validation evaluator computing overall and per-domain quality metrics."""

import math
from collections.abc import Iterable
from contextlib import nullcontext
from itertools import islice
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from helion.losses.objectives.cross_entropy import CrossEntropyLoss
from helion.losses.objectives.fused_mtp_loss import FusedMtpLoss
from helion.metrics.quality.bits_per_byte import BitsPerByte
from helion.metrics.quality.context_position_loss import ContextPositionLoss
from helion.metrics.quality.domain_loss import DomainLoss
from helion.metrics.quality.mtp_quality_metric import MtpQualityMetric
from helion.metrics.quality.perplexity import Perplexity


def _autocast_ctx(device: torch.device, precision: str) -> Any:
    if device.type == "cuda" and precision in ("bf16", "fp16"):
        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype)
    if device.type == "cpu" and precision == "bf16":
        return torch.autocast(device_type="cpu", dtype=torch.bfloat16)
    return nullcontext()


class Validator:
    """Runs no-grad validation over packed batches and computes quality metrics."""

    def __init__(self, ignore_index: int = -100, max_batches: int | None = None) -> None:
        """Configure ignored label index and optional validation batch cap."""
        if max_batches is not None and max_batches < 1:
            raise ValueError(f"max_batches must be >= 1, got {max_batches}.")
        self.ignore_index = ignore_index
        self.max_batches = max_batches
        self._ce = CrossEntropyLoss(ignore_index=ignore_index)
        self._fused_mtp = FusedMtpLoss(ignore_index=ignore_index)

    def _eval_batch(
        self,
        model: nn.Module,
        batch: dict[str, Tensor],
        dev: torch.device,
        precision: str,
        num_loops: int | None = None,
    ) -> tuple[float, float, dict[str, Any]]:
        input_ids = batch["input_ids"].to(dev)
        labels = batch["labels"].to(dev)
        raw_mask = batch.get("loss_mask")
        loss_mask = raw_mask.to(dev) if raw_mask is not None else None
        mtp_offsets: dict[int, Tensor] | None = None
        with _autocast_ctx(dev, precision):
            out = model(input_ids, num_loops=num_loops) if num_loops is not None else model(input_ids)  # noqa: E501
            if (
                isinstance(out, dict)
                and out.get("mtp_hidden_states") is not None
                and hasattr(model, "lm_head")
            ):
                lm_head = model.lm_head
                raw_w = getattr(lm_head, "weight", None)
                assert isinstance(raw_w, Tensor)
                mtp_res = self._fused_mtp(
                    out["mtp_hidden_states"],
                    raw_w,
                    labels,
                    loss_mask=loss_mask,
                    coeff=1.0,
                    use_fused=True,
                )
                mtp_offsets = mtp_res["per_offset_loss"]
        logits = out["logits"] if isinstance(out, dict) else out
        ce_out = self._ce(logits, labels, loss_mask=loss_mask)
        valid = (labels != self.ignore_index).float()
        if loss_mask is not None:
            valid = valid * loss_mask.float()
        n_tok = float(valid.sum().item())
        nll = float(ce_out["per_token_loss"].sum().item())
        main_loss_val = float(ce_out["loss"].item())
        step_out: dict[str, Any] = {
            "loss": main_loss_val, "main_loss": main_loss_val, "total_nll": nll,
            "num_tokens": n_tok, "num_bytes": batch.get("num_bytes"), "logits": logits,
            "labels": labels, "loss_mask": loss_mask, "per_token_loss": ce_out["per_token_loss"],
            "domain_id": batch.get("domain_id"), "mtp_per_offset_loss": mtp_offsets,
        }
        return nll, n_tok, step_out

    def _make_metrics(self, domain_names: dict[int, str] | None) -> tuple[Any, ...]:
        """Construct fresh validation metric accumulators."""
        return (
            Perplexity(),
            BitsPerByte(),
            DomainLoss(domain_names=domain_names),
            ContextPositionLoss(),
            MtpQualityMetric(),
        )

    def evaluate(
        self,
        model: nn.Module,
        loader: Iterable[dict[str, Tensor]],
        device: torch.device | str = "cpu",
        precision: str = "bf16",
        domain_names: dict[int, str] | None = None,
        num_loops: int | None = None,
    ) -> dict[str, float]:
        """Return ``val/loss``, ``val/perplexity``, ``val/bits_per_byte``, per-domain
        loss/perplexity, and context-position loss.
        """
        dev = torch.device(device)
        was_training = model.training
        model.eval()
        metrics = self._make_metrics(domain_names)
        total_nll, total_tokens = 0.0, 0.0
        with torch.no_grad():
            batch_iter = (
                islice(loader, self.max_batches) if self.max_batches is not None else loader
            )
            for batch in batch_iter:
                nll, n_tok, step_out = self._eval_batch(
                    model, batch, dev, precision, num_loops=num_loops
                )
                total_nll += nll
                total_tokens += n_tok
                for metric in metrics:
                    metric.update(step_out)
        if was_training:
            model.train()
        if total_tokens <= 0.0:
            return {}
        results: dict[str, float] = {"val/loss": total_nll / total_tokens}
        for metric in metrics:
            for key, val in metric.compute().items():
                results[f"val/{key}"] = val
                if key.startswith("domain_loss/"):
                    dom = key.removeprefix("domain_loss/")
                    results[f"val/domain_perplexity/{dom}"] = math.exp(min(val, 80.0))
        return results

    def evaluate_all_loops(
        self,
        model: nn.Module,
        loader: Iterable[dict[str, Tensor]],
        max_loops: int,
        device: torch.device | str = "cpu",
        precision: str = "bf16",
        domain_names: dict[int, str] | None = None,
    ) -> dict[str, float]:
        """Evaluate every loop depth ``k=1..max_loops``, emitting ``val/k{k}/...`` metrics."""
        combined: dict[str, float] = {}
        default_k = int(getattr(model, "num_loops", max_loops))
        default_k = max(1, min(default_k, max_loops))
        for k in range(1, max_loops + 1):
            if hasattr(loader, "set_epoch"):
                loader.set_epoch(0)
            res = self.evaluate(
                model, loader, device=device, precision=precision,
                domain_names=domain_names, num_loops=k,
            )
            for key, val in res.items():
                suffix = key.removeprefix("val/")
                combined[f"val/k{k}/{suffix}"] = val
            if k == default_k:
                combined.update(res)
        if (
            max_loops >= 2
            and "val/k1/loss" in combined
            and f"val/k{max_loops}/loss" in combined
        ):
            combined["val/loop_gain/k1_minus_kmax_loss"] = (
                combined["val/k1/loss"] - combined[f"val/k{max_loops}/loss"]
            )
            if "val/k1/perplexity" in combined and f"val/k{max_loops}/perplexity" in combined:
                combined["val/loop_gain/kmax_over_k1_ppl"] = combined[
                    f"val/k{max_loops}/perplexity"
                ] / max(combined["val/k1/perplexity"], 1e-12)
        return combined
