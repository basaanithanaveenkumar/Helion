"""Pure-PyTorch autoregressive rollout sampler and causal log-prob helper for PPO/GRPO."""

from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class RolloutSampler:
    """Samples online token completions and computes aligned response log-probabilities."""

    def __init__(
        self,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_p: float = 1.0,
        stop_token_ids: Iterable[int] = (),
        pad_token_id: int = 0,
    ) -> None:
        """Validate sampling hyperparameters and store stop/pad token IDs."""
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}.")
        if temperature < 0.0:
            raise ValueError(f"temperature must be >= 0, got {temperature}.")
        if not 0.0 < top_p <= 1.0:
            raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p}.")
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.stop_token_ids = frozenset(int(tid) for tid in stop_token_ids)
        self.pad_token_id = int(pad_token_id)

    @staticmethod
    def extract_logits(output: Any) -> Tensor:
        """Extract logits ``(B, T, V)`` from a raw Tensor or model output dict."""
        if isinstance(output, Tensor):
            return output
        if isinstance(output, dict) and "logits" in output:
            return output["logits"]
        raise TypeError(f"Expected Tensor or dict with 'logits', got {type(output)}.")

    @staticmethod
    def sequence_log_probs(
        logits: Tensor,
        sequences: Tensor,
        response_mask: Tensor | None = None,
    ) -> Tensor:
        """Compute causal per-token log-probs ``(B, T-1)`` aligned to ``sequences[:, 1:]``."""
        if logits.ndim != 3 or sequences.ndim != 2:
            raise ValueError(
                f"Expected logits (B, T, V) and sequences (B, T), "
                f"got {tuple(logits.shape)} and {tuple(sequences.shape)}."
            )
        if logits.shape[:2] != sequences.shape:
            raise ValueError(
                f"Shape mismatch: logits[:2]={tuple(logits.shape[:2])}, "
                f"sequences={tuple(sequences.shape)}."
            )
        # Step 1: shift logits left and target tokens right for causal next-token alignment.
        shifted_logits = logits[:, :-1, :].float()  # (B, T-1, V)
        target_tokens = sequences[:, 1:]  # (B, T-1)
        # Step 2: compute log-softmax over vocabulary and gather actual token log-probs.
        log_probs_vocab = F.log_softmax(shifted_logits, dim=-1)  # (B, T-1, V)
        gather_index = target_tokens.unsqueeze(-1)  # (B, T-1, 1)
        gathered = torch.gather(log_probs_vocab, dim=-1, index=gather_index)  # (B, T-1, 1)
        token_log_probs = gathered.squeeze(-1)  # (B, T-1)
        # Step 3: optionally zero out prompt and post-EOS positions.
        if response_mask is not None:
            mask = response_mask.to(token_log_probs.dtype)  # (B, T-1)
            token_log_probs = token_log_probs * mask  # (B, T-1)
        return token_log_probs

    @staticmethod
    def _filter_top_p(logits: Tensor, top_p: float) -> Tensor:
        """Mask low-probability tail tokens outside the cumulative ``top_p`` nucleus."""
        if top_p >= 1.0:
            return logits
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)  # (N, V), (N, V)
        sorted_probs = F.softmax(sorted_logits, dim=-1)  # (N, V)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)  # (N, V)
        drop_sorted = cum_probs > top_p  # (N, V)
        drop_sorted[:, 1:] = drop_sorted[:, :-1].clone()  # shift right to keep first token
        drop_sorted[:, 0] = False  # always retain top-1 token
        drop_mask = torch.zeros_like(drop_sorted)  # (N, V)
        drop_mask.scatter_(dim=-1, index=sorted_idx, src=drop_sorted)  # map back to vocab order
        return logits.masked_fill(drop_mask, float("-inf"))  # (N, V)

    def _select_next_token(self, step_logits: Tensor) -> tuple[Tensor, Tensor]:
        """Select the next token ``(N,)`` and its log-probability ``(N,)``."""
        float_logits = step_logits.float()  # (N, V)
        if self.temperature == 0.0:
            log_probs = F.log_softmax(float_logits, dim=-1)  # (N, V)
            next_token = torch.argmax(log_probs, dim=-1)  # (N,)
            chosen_logp = log_probs.gather(-1, next_token.unsqueeze(-1)).squeeze(-1)  # (N,)
            return next_token, chosen_logp
        scaled = float_logits / self.temperature  # (N, V)
        filtered = self._filter_top_p(scaled, self.top_p)  # (N, V)
        log_probs = F.log_softmax(filtered, dim=-1)  # (N, V)
        probs = log_probs.exp()  # (N, V)
        next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)  # (N,)
        chosen_logp = log_probs.gather(-1, next_token.unsqueeze(-1)).squeeze(-1)  # (N,)
        return next_token, chosen_logp

    def _update_finished(self, next_tokens: Tensor, finished: Tensor) -> Tensor:
        """Mark sequences that just emitted any stop token ID as finished."""
        if not self.stop_token_ids:
            return finished
        hit_stop = torch.zeros_like(finished)  # (N,)
        for stop_id in self.stop_token_ids:
            hit_stop = hit_stop | (next_tokens == stop_id)  # (N,)
        return finished | hit_stop  # (N,)

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        prompt_ids: Tensor,
        num_samples: int = 1,
    ) -> dict[str, Tensor]:
        """Autoregressively sample ``num_samples`` completions per prompt under ``no_grad``."""
        if prompt_ids.ndim != 2 or prompt_ids.shape[1] < 1:
            raise ValueError(f"Expected prompt_ids (B, T>=1), got {tuple(prompt_ids.shape)}.")
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}.")
        was_training = model.training
        model.eval()
        # Step 1: repeat prompts across the rollout group.
        sequences = prompt_ids.repeat_interleave(num_samples, dim=0)  # (N, T_p)
        batch_size = sequences.shape[0]
        prompt_len = sequences.shape[1]
        device = sequences.device
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)  # (N,)
        step_masks: list[Tensor] = []
        step_logps: list[Tensor] = []
        # Step 2: generate up to max_new_tokens one step at a time.
        try:
            for _ in range(self.max_new_tokens):
                logits = self.extract_logits(model(sequences))  # (N, T_cur, V)
                last_logits = logits[:, -1, :]  # (N, V)
                next_tokens, chosen_logp = self._select_next_token(last_logits)  # (N,), (N,)
                active = ~finished  # (N,)
                pad_vec = torch.full_like(next_tokens, self.pad_token_id)  # (N,)
                next_tokens = torch.where(active, next_tokens, pad_vec)  # (N,)
                chosen_logp = torch.where(active, chosen_logp, torch.zeros_like(chosen_logp))  # (N,)  # noqa: E501
                next_col = next_tokens.unsqueeze(-1)  # (N, 1)
                sequences = torch.cat([sequences, next_col], dim=-1)  # (N, T_cur+1)
                step_masks.append(active.float())  # (N,)
                step_logps.append(chosen_logp)  # (N,)
                finished = self._update_finished(next_tokens, finished)  # (N,)
                if bool(finished.all().item()):
                    break
        finally:
            if was_training:
                model.train()
        # Step 3: align response masks and old log-probs to sequences[:, 1:].
        gen_len = len(step_masks)
        prompt_pad = torch.zeros((batch_size, prompt_len - 1), dtype=torch.float32, device=device)  # (N, T_p-1)  # noqa: E501
        gen_mask = torch.stack(step_masks, dim=-1)  # (N, T_gen)
        gen_logp = torch.stack(step_logps, dim=-1)  # (N, T_gen)
        response_mask = torch.cat([prompt_pad, gen_mask], dim=-1)  # (N, T_p-1+T_gen)
        old_log_probs = torch.cat([prompt_pad.to(gen_logp.dtype), gen_logp], dim=-1)  # (N, T_p-1+T_gen)  # noqa: E501
        return {
            "sequences": sequences,
            "response_mask": response_mask,
            "old_log_probs": old_log_probs,
            "prompt_len": torch.tensor(prompt_len, dtype=torch.long, device=device),
            "generated_len": torch.tensor(gen_len, dtype=torch.long, device=device),
        }
