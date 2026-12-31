"""Mechanistic Phase-1 probe validating RLP counterfactual thought use and EMA health."""

import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _extract_logits(output: object) -> Tensor:
    """Extract logits tensor from a dict- or tensor-returning model."""
    if isinstance(output, dict):
        logits = output.get("logits")
        if not isinstance(logits, Tensor):
            raise TypeError("Model dict output must contain a Tensor under key 'logits'.")
        return logits
    if isinstance(output, Tensor):
        return output
    raise TypeError(f"Unsupported model output type: {type(output).__name__}.")


def _target_nll(model: nn.Module, seq: Tensor, target_ids: Tensor) -> float:
    """Compute mean NLL of ``target_ids`` given ``seq`` containing ``[..., target_ids]``."""
    k = target_ids.shape[1]
    logits = _extract_logits(model(seq))  # (B, S, V)
    pred_logits = logits[:, -k - 1 : -1, :].float()  # (B, k, V)
    loss = F.cross_entropy(
        pred_logits.reshape(-1, pred_logits.shape[-1]),
        target_ids.reshape(-1),
    )
    return float(loss.detach().item())


def _sequence_ppl(model: nn.Module, input_ids: Tensor) -> float:
    """Compute full-sequence no-think perplexity on ``input_ids``."""
    logits = _extract_logits(model(input_ids[:, :-1])).float()  # (B, T - 1, V)
    nll = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        input_ids[:, 1:].reshape(-1),
    )
    return float(math.exp(min(float(nll.detach().item()), 50.0)))


class RlpThoughtSwapProbe:
    """Evaluates counterfactual thought-swap NLL gains and EMA vs student perplexity."""

    def __init__(
        self,
        think_start_id: int,
        think_end_id: int,
        min_gain: float = 0.0,
    ) -> None:
        """Configure special token IDs and minimum gain threshold for counterfactual pass."""
        self.think_start_id = int(think_start_id)
        self.think_end_id = int(think_end_id)
        self.min_gain = float(min_gain)

    @torch.no_grad()
    def evaluate_counterfactual(
        self,
        model: nn.Module,
        prefix_ids: Tensor,
        thought_ids: Tensor,
        target_ids: Tensor,
    ) -> dict[str, float | bool]:
        """Compare trained-thought NLL against no-thought and shuffled-thought NLL."""
        if prefix_ids.ndim != 2 or thought_ids.ndim != 2 or target_ids.ndim != 2:
            raise ValueError("prefix_ids, thought_ids, and target_ids must all be 2D tensors.")
        batch_size = prefix_ids.shape[0]
        if thought_ids.shape[0] != batch_size or target_ids.shape[0] != batch_size:
            raise ValueError(
                "Batch dimensions of prefix_ids, thought_ids, and target_ids must match."
            )
        was_training = model.training
        model.eval()
        try:
            start_col = torch.full(
                (batch_size, 1), self.think_start_id, dtype=torch.long, device=prefix_ids.device
            )
            end_col = torch.full(
                (batch_size, 1), self.think_end_id, dtype=torch.long, device=prefix_ids.device
            )
            trained_seq = torch.cat(
                [prefix_ids, start_col, thought_ids, end_col, target_ids], dim=1
            )
            no_thought_seq = torch.cat([prefix_ids, target_ids], dim=1)
            shifted_idx = (torch.arange(batch_size, device=prefix_ids.device) + 1) % batch_size
            shuffled_thoughts = (
                thought_ids[shifted_idx] if batch_size > 1 else thought_ids.flip(dims=[1])
            )
            shuffled_seq = torch.cat(
                [prefix_ids, start_col, shuffled_thoughts, end_col, target_ids], dim=1
            )
            trained_nll = _target_nll(model, trained_seq, target_ids)
            no_thought_nll = _target_nll(model, no_thought_seq, target_ids)
            shuffled_nll = _target_nll(model, shuffled_seq, target_ids)
        finally:
            if was_training:
                model.train()
        gain_nothink = no_thought_nll - trained_nll
        gain_shuffled = shuffled_nll - trained_nll
        return {
            "trained_nll": trained_nll,
            "no_thought_nll": no_thought_nll,
            "shuffled_nll": shuffled_nll,
            "info_gain_vs_nothink": gain_nothink,
            "info_gain_vs_shuffled": gain_shuffled,
            "passes_counterfactual": bool(
                gain_nothink > self.min_gain and gain_shuffled > self.min_gain
            ),
        }

    @torch.no_grad()
    def check_ema_integrity(
        self,
        student: nn.Module,
        teacher: nn.Module,
        input_ids: Tensor,
        max_ppl_ratio: float = 2.0,
    ) -> dict[str, float | bool]:
        """Compare no-think perplexity of student vs lagged EMA teacher on ``input_ids``."""
        if input_ids.ndim != 2 or input_ids.shape[1] < 2:
            raise ValueError(f"Expected 2D input_ids with T >= 2, got {tuple(input_ids.shape)}.")
        s_train, t_train = student.training, teacher.training
        student.eval()
        teacher.eval()
        try:
            student_ppl = _sequence_ppl(student, input_ids)
            ema_ppl = _sequence_ppl(teacher, input_ids)
        finally:
            if s_train:
                student.train()
            if t_train:
                teacher.train()
        ratio = ema_ppl / max(student_ppl, 1e-12)
        return {
            "student_nothink_ppl": student_ppl,
            "ema_nothink_ppl": ema_ppl,
            "ppl_ratio": ratio,
            "passes_ema_integrity": bool(ratio <= max_ppl_ratio and math.isfinite(ratio)),
        }

    def format_traces(
        self,
        prefix_ids: Tensor,
        thought_ids: Tensor,
        target_ids: Tensor,
        rewards: Tensor,
        decode_fn: Callable[[list[int]], str] | None = None,
    ) -> list[str]:
        """Format readable trace summaries combining prefix, thought, target, and reward."""

        def _fmt(ids: Tensor) -> str:
            vals = [int(v) for v in ids.detach().cpu().tolist()]
            return decode_fn(vals) if decode_fn is not None else str(vals)

        traces: list[str] = []
        for idx in range(prefix_ids.shape[0]):
            reward = float(rewards[idx].detach().item())
            traces.append(
                f"[{idx}] reward={reward:+.4f} | prefix={_fmt(prefix_ids[idx])} | "
                f"<think>{_fmt(thought_ids[idx])}</think> | target={_fmt(target_ids[idx])}"
            )
        return traces
