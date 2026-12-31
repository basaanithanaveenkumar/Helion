"""Prefix-shared parallel thought rollout engine with optional ElrKvCache fork."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from helion.inference.elr_kv_cache import ElrKvCache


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


def _safe_entropy(log_probs: Tensor) -> Tensor:
    """Compute FP32 entropy avoiding ``0 * -inf = NaN``."""
    probs = torch.exp(log_probs)  # (G, V)
    safe_lp = torch.where(probs > 0, log_probs, log_probs.new_zeros(()))  # (G, V)
    return -(probs * safe_lp).sum(dim=-1)  # (G,)


class ThoughtRolloutEngine:
    """Samples ``G`` parallel ``<think>...</think>`` trajectories from a shared context prefix."""

    def __init__(
        self,
        think_start_id: int,
        think_end_id: int,
        max_thought_tokens: int = 128,
        min_thought_tokens: int = 1,
        temperature: float = 0.8,
        dynamic_budget: bool = False,
        min_budget_tokens: int = 32,
        use_kv_cache: bool = True,
        seed: int = 42,
    ) -> None:
        """Initialize rollout bounds, special-token IDs, temperature, and KV-cache setting."""
        if max_thought_tokens < 1:
            raise ValueError(f"max_thought_tokens must be >= 1, got {max_thought_tokens}.")
        if not (0 <= min_thought_tokens <= max_thought_tokens):
            raise ValueError(
                f"min_thought_tokens ({min_thought_tokens}) must be in [0, {max_thought_tokens}]."
            )
        if not (1 <= min_budget_tokens <= max_thought_tokens):
            raise ValueError(
                f"min_budget_tokens ({min_budget_tokens}) must be in [1, {max_thought_tokens}]."
            )
        if float(temperature) <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")
        self.think_start_id = int(think_start_id)
        self.think_end_id = int(think_end_id)
        self.max_thought_tokens = int(max_thought_tokens)
        self.min_thought_tokens = int(min_thought_tokens)
        self.temperature = float(temperature)
        self.dynamic_budget = bool(dynamic_budget)
        self.min_budget_tokens = int(min_budget_tokens)
        self.use_kv_cache = bool(use_kv_cache)
        self._generator = torch.Generator(device="cpu").manual_seed(int(seed))

    def _draw_budget(self) -> int:
        """Return hard ``max_thought_tokens`` or randomized budget when ``dynamic_budget`` is on."""
        if not self.dynamic_budget or self.min_budget_tokens >= self.max_thought_tokens:
            return self.max_thought_tokens
        return int(
            torch.randint(
                self.min_budget_tokens,
                self.max_thought_tokens + 1,
                (1,),
                generator=self._generator,
            ).item()
        )

    def _sample_step(self, logits: Tensor, step_idx: int) -> tuple[Tensor, Tensor, Tensor]:
        """Sample next token IDs, log-probs, and entropies from ``(G, V)`` logits."""
        scaled = logits.float() / self.temperature  # (G, V)
        if step_idx < self.min_thought_tokens:
            scaled = scaled.clone()
            scaled[:, self.think_end_id] = float("-inf")
        log_probs = F.log_softmax(scaled, dim=-1)  # (G, V)
        probs = torch.exp(log_probs)  # (G, V)
        entropy = _safe_entropy(log_probs)  # (G,)
        drawn = torch.multinomial(probs.detach().cpu(), num_samples=1, generator=self._generator)
        token_ids = drawn.squeeze(-1).to(device=logits.device, dtype=torch.long)  # (G,)
        chosen_lp = log_probs.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)  # (G,)
        return token_ids, chosen_lp, entropy

    def _prefill_kv(
        self, model: nn.Module, prefix_ids: Tensor, group_size: int
    ) -> tuple[Tensor, ElrKvCache | None]:
        """Prefill prefix + ``<think>`` once and fork KV cache when model writes to it."""
        think_tok = torch.full(
            (1, 1), self.think_start_id, dtype=torch.long, device=prefix_ids.device
        )
        prompt = torch.cat([prefix_ids, think_tok], dim=1)  # (1, P + 1)
        if not self.use_kv_cache:
            logits = _extract_logits(model(prompt))[:, -1, :]  # (1, V)
            return logits.expand(group_size, -1), None
        parent_cache = ElrKvCache(mode="last_loop")
        with parent_cache.step(prompt.shape[1]):
            logits = _extract_logits(model(prompt))[:, -1, :]  # (1, V)
        if parent_cache.num_slots() == 0:
            return logits.expand(group_size, -1), None
        forked = parent_cache.fork(group_size)
        return logits.expand(group_size, -1), forked

    @torch.no_grad()
    def rollout(
        self,
        model: nn.Module,
        prefix_ids: Tensor,
        group_size: int,
    ) -> dict[str, Tensor]:
        """Generate ``G`` thought rollouts from prefix ``(1, P)`` and return rollout tensors."""
        if prefix_ids.ndim != 2 or prefix_ids.shape[0] != 1:
            raise ValueError(f"Expected prefix_ids of shape (1, P), got {tuple(prefix_ids.shape)}.")
        if group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {group_size}.")
        was_training = model.training
        model.eval()
        try:
            return self._run_rollout(model, prefix_ids, group_size)
        finally:
            if was_training:
                model.train()

    def _run_rollout(
        self, model: nn.Module, prefix_ids: Tensor, group_size: int
    ) -> dict[str, Tensor]:
        """Execute autoregressive decoding loop across ``group_size`` parallel trajectories."""
        budget = self._draw_budget()
        device = prefix_ids.device
        next_logits, cache = self._prefill_kv(model, prefix_ids, group_size)
        think_col = torch.full(
            (group_size, 1), self.think_start_id, dtype=torch.long, device=device
        )
        history = torch.cat([prefix_ids.expand(group_size, -1), think_col], dim=1)  # (G, P + 1)
        active = torch.ones(group_size, dtype=torch.bool, device=device)  # (G,)
        ids_list: list[Tensor] = []
        lp_list: list[Tensor] = []
        mask_list: list[Tensor] = []
        ent_list: list[Tensor] = []
        for step_idx in range(budget):
            tok, lp, ent = self._sample_step(next_logits, step_idx)
            mask = active.clone()  # (G,)
            tok = torch.where(active, tok, tok.new_full((), self.think_end_id))  # (G,)
            ids_list.append(tok)
            lp_list.append(torch.where(mask, lp, lp.new_zeros(())))
            mask_list.append(mask)
            ent_list.append(torch.where(mask, ent, ent.new_zeros(())))
            active = active & (tok != self.think_end_id)
            if not active.any() or step_idx + 1 == budget:
                break
            if cache is not None:
                with cache.step(1):
                    next_logits = _extract_logits(model(tok.unsqueeze(1)))[:, -1, :]  # (G, V)
            else:
                history = torch.cat([history, tok.unsqueeze(1)], dim=1)  # (G, P + 1 + step)
                next_logits = _extract_logits(model(history))[:, -1, :]  # (G, V)
        return self._pack_outputs(ids_list, lp_list, mask_list, ent_list, active)

    def _pack_outputs(
        self,
        ids_list: list[Tensor],
        lp_list: list[Tensor],
        mask_list: list[Tensor],
        ent_list: list[Tensor],
        active: Tensor,
    ) -> dict[str, Tensor]:
        """Stack per-step lists into final rollout dictionary tensors."""
        thought_ids = torch.stack(ids_list, dim=1)  # (G, L)
        old_log_probs = torch.stack(lp_list, dim=1)  # (G, L)
        thought_mask = torch.stack(mask_list, dim=1)  # (G, L)
        entropies = torch.stack(ent_list, dim=1)  # (G, L)
        lengths = thought_mask.sum(dim=-1)  # (G,)
        denom = lengths.to(entropies.dtype).clamp_min(1.0)  # (G,)
        mean_ent = entropies.sum(dim=-1) / denom  # (G,)
        return {
            "thought_ids": thought_ids,
            "old_log_probs": old_log_probs,
            "thought_mask": thought_mask,
            "truncated": active,
            "closed": ~active,
            "thought_lengths": lengths,
            "thought_entropy": mean_ent,
        }
