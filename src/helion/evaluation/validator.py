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
from helion.metrics.quality.bits_per_byte import BitsPerByte
from helion.metrics.quality.context_position_loss import ContextPositionLoss
from helion.metrics.quality.domain_loss import DomainLoss
from helion.metrics.quality.next_token_error_rate import NextTokenErrorRate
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
        with _autocast_ctx(dev, precision):
            out = model(input_ids, num_loops=num_loops) if num_loops is not None else model(input_ids)  # noqa: E501
        logits = out["logits"] if isinstance(out, dict) else out
        ce_out = self._ce(logits, labels, loss_mask=loss_mask)
        valid = (labels != self.ignore_index).float()
        if loss_mask is not None:
            valid = valid * loss_mask.float()
        n_tok = float(valid.sum().item())
        nll = float(ce_out["per_token_loss"].sum().item())
        step_out: dict[str, Any] = {
            "loss": float(ce_out["loss"].item()), "total_nll": nll, "num_tokens": n_tok,
            "num_bytes": batch.get("num_bytes"), "logits": logits, "labels": labels,
            "loss_mask": loss_mask, "per_token_loss": ce_out["per_token_loss"],
            "domain_id": batch.get("domain_id"),
        }
        return nll, n_tok, step_out

    def _make_metrics(self, domain_names: dict[int, str] | None) -> tuple[Any, ...]:
        """Construct fresh validation metric accumulators."""
        return (
            Perplexity(),
            NextTokenErrorRate(ignore_index=self.ignore_index),
            BitsPerByte(),
            DomainLoss(domain_names=domain_names),
            ContextPositionLoss(),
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
        """Return ``val/loss``, ``val/perplexity``, ``val/next_token_error_rate``,
        ``val/bits_per_byte``, per-domain loss/perplexity, and context-position loss.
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
        return combined
