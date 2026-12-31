"""Single-step RLP continual/mid-training orchestrator with optional NTP anchor."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.optim import Optimizer

from helion.data.tokenization.special_tokens import SpecialTokens
from helion.rl.algorithms.rlp_loss import RlpLoss
from helion.rl.config.rlp_config import RlpConfig
from helion.rl.policies.ema_teacher import EmaTeacher
from helion.rl.policies.position_sampler import PositionSampler
from helion.rl.policies.thought_rollout_engine import ThoughtRolloutEngine
from helion.rl.rewards.info_gain_reward import InfoGainReward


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


def _resolve_think_ids(config: RlpConfig, vocab_size: int | None) -> tuple[int, int]:
    """Resolve ``<think>`` and ``</think>`` IDs from config or ``SpecialTokens``."""
    if config.think_start_id is not None and config.think_end_id is not None:
        return config.think_start_id, config.think_end_id
    if vocab_size is None:
        raise ValueError(
            "Provide vocab_size or set both think_start_id and think_end_id in RlpConfig."
        )
    special = SpecialTokens(vocab_size)
    start_id = (
        config.think_start_id if config.think_start_id is not None else special.id_of("<think>")
    )
    end_id = config.think_end_id if config.think_end_id is not None else special.id_of("</think>")
    return start_id, end_id


class RlpStep:
    """Executes one RLP update step: sample, baseline, rollout, reward, loss, opt, EMA."""

    def __init__(
        self,
        config: RlpConfig,
        model: nn.Module,
        optimizer: Optimizer,
        vocab_size: int | None = None,
        use_kv_cache: bool = True,
    ) -> None:
        """Bind RLP config, student model, optimizer, teacher, sampler, and rollout engine."""
        self.config = config
        self.model = model
        self.optimizer = optimizer
        start_id, end_id = _resolve_think_ids(config, vocab_size)
        self.think_start_id = start_id
        self.think_end_id = end_id
        self.teacher = EmaTeacher(mode=config.teacher_mode, tau=config.ema_tau)
        self.sampler = PositionSampler(
            config.position_sampler, config.entropy_top_frac, config.seed
        )
        self.rollout_engine = ThoughtRolloutEngine(
            start_id,
            end_id,
            config.max_thought_tokens,
            config.min_thought_tokens,
            config.temperature,
            config.dynamic_budget,
            config.min_budget_tokens,
            use_kv_cache,
            config.seed,
        )
        self.reward_fn = InfoGainReward(config.truncation_penalty, config.lookahead_k)
        self.loss_fn = RlpLoss(
            config.advantage_mode, config.clip_eps_low, config.clip_eps_high, config.kl_coeff
        )

    def _score_rollout(
        self,
        prefix_ids: Tensor,
        thought_ids: Tensor,
        target_ids: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Compute on-policy thought log-probs ``(G, L)`` and reasoned target sum ``(G,)``."""
        group_size, thought_len = thought_ids.shape
        prefix_len = prefix_ids.shape[1]
        k = target_ids.shape[1]
        think_col = torch.full(
            (group_size, 1), self.think_start_id, dtype=torch.long, device=prefix_ids.device
        )
        full_seq = torch.cat(
            [prefix_ids.expand(group_size, -1), think_col, thought_ids, target_ids],
            dim=1,
        )  # (G, P + 1 + L + k)
        logits = _extract_logits(self.model(full_seq))  # (G, P + 1 + L + k, V)
        # Thought token u is predicted from position P + u (the <think> token predicts u=0).
        # Match rollout sampling temperature so initial importance ratio == 1.0.
        t_logits = (
            logits[:, prefix_len : prefix_len + thought_len, :].float() / self.config.temperature
        )  # (G, L, V)
        t_lp = F.log_softmax(t_logits, dim=-1)  # (G, L, V)
        thought_lp = t_lp.gather(-1, thought_ids.unsqueeze(-1)).squeeze(-1)  # (G, L)
        # Target tokens follow the thought sequence; predict from the last thought / target shifts.
        pred_start = prefix_len + thought_len
        y_logits = logits[:, pred_start : pred_start + k, :]  # (G, k, V)
        y_lp = F.log_softmax(y_logits.float(), dim=-1)  # (G, k, V)
        pred_evidence = y_lp.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1).sum(dim=-1)  # (G,)
        return thought_lp, pred_evidence

    def _position_objective(
        self,
        prefix_ids: Tensor,
        target_ids: Tensor,
        ema_evidence: Tensor,
    ) -> tuple[Tensor, dict[str, float]]:
        """Run rollout + reward + clipped surrogate loss for one sampled target position."""
        rollout = self.rollout_engine.rollout(self.model, prefix_ids, self.config.group_size)
        thought_ids = rollout["thought_ids"]  # (G, L)
        old_lp = rollout["old_log_probs"]  # (G, L)
        thought_mask = rollout["thought_mask"]  # (G, L)
        truncated = rollout["truncated"]  # (G,)
        on_lp, pred_ev = self._score_rollout(
            prefix_ids, thought_ids, target_ids.expand(self.config.group_size, -1)
        )
        rew_out = self.reward_fn.compute(pred_ev.detach(), ema_evidence.detach(), truncated)
        loss_out = self.loss_fn(
            log_probs=on_lp,
            old_log_probs=old_lp,
            rewards=rew_out["rewards"],
            thought_mask=thought_mask,
        )
        stats = {
            "rlp_loss": float(loss_out["loss"].detach().item()),
            "rlp_info_gain_mean": float(rew_out["info_gain"].mean().detach().item()),
            "rlp_positive_gain_rate": float(rew_out["positive_gain_rate"].detach().item()),
            "rlp_thought_len_mean": float(
                rollout["thought_lengths"].float().mean().detach().item()
            ),
            "rlp_truncation_rate": float(truncated.float().mean().detach().item()),
            "rlp_thought_entropy": float(rollout["thought_entropy"].mean().detach().item()),
            "rlp_kl": float(loss_out["kl"].detach().item()),
        }
        return loss_out["loss"], stats

    def _apply_ntp_and_step(self, input_ids: Tensor, mean_rlp_loss: Tensor) -> float:
        """Add optional hybrid NTP CE anchor, backpropagate, clip, step, and update EMA."""
        ntp_loss_val = 0.0
        step_loss = mean_rlp_loss
        if self.config.lambda_ntp > 0.0:
            ntp_logits = _extract_logits(self.model(input_ids[:, :-1]))  # (B, T - 1, V)
            ntp_loss = F.cross_entropy(
                ntp_logits.reshape(-1, ntp_logits.shape[-1]),
                input_ids[:, 1:].reshape(-1),
            )
            step_loss = step_loss + self.config.lambda_ntp * ntp_loss
            ntp_loss_val = float(ntp_loss.detach().item())
        step_loss.backward()
        if self.config.grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
        self.optimizer.step()
        self.teacher.update(self.model)
        return ntp_loss_val

    def run_step(self, input_ids: Tensor) -> dict[str, float]:
        """Run one full RLP (+ optional hybrid NTP anchor) step on batch ``(B, T)``."""
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids (B, T), got {tuple(input_ids.shape)}.")
        k = self.config.lookahead_k
        self.optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            base_logits = _extract_logits(self.model(input_ids))  # (B, T, V)
            positions = self.sampler.sample(base_logits, self.config.num_positions, lookahead_k=k)[
                "positions"
            ]
            ema_ev = self.teacher.log_evidence(
                self.model, input_ids, positions, lookahead_k=k
            )  # (B, M)
        total_loss = torch.zeros((), dtype=torch.float32, device=input_ids.device)
        agg: dict[str, float] = {}
        count = 0
        for b in range(input_ids.shape[0]):
            for m in range(positions.shape[1]):
                pos = int(positions[b, m].item())
                pos_loss, stats = self._position_objective(
                    input_ids[b : b + 1, :pos], input_ids[b : b + 1, pos : pos + k], ema_ev[b, m]
                )
                total_loss = total_loss + pos_loss
                for key, val in stats.items():
                    agg[key] = agg.get(key, 0.0) + val
                count += 1
        ntp_loss_val = self._apply_ntp_and_step(input_ids, total_loss / float(max(count, 1)))
        result = {key: val / float(max(count, 1)) for key, val in agg.items()}
        result["rlp_ntp_loss"] = ntp_loss_val
        return result
