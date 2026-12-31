"""Strict FP32 LM-head projection and log-softmax wrapper for MiniMax-M1 CISPO."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class Fp32LmHeadWrapper(nn.Module):
    """Wraps a language-model head to compute logits and log-probs in strict ``float32``.

    Prevents BF16/FP8 rollout-vs-learner log-probability mismatch during RL updates
    without mutating the underlying projection weights.
    """

    def __init__(self, lm_head: nn.Module) -> None:
        """Bind an ``nn.Linear`` or callable projection returning vocabulary logits."""
        super().__init__()
        self.lm_head = lm_head

    def _project_fp32(self, hidden_fp32: Tensor) -> Tensor:
        """Project ``float32`` hidden states to ``float32`` logits without mutating weights."""
        if isinstance(self.lm_head, nn.Linear):
            weight_fp32 = self.lm_head.weight.float()  # (V, D)
            bias_fp32 = None if self.lm_head.bias is None else self.lm_head.bias.float()  # (V,)
            return F.linear(hidden_fp32, weight_fp32, bias_fp32)  # (..., V)
        device_type = hidden_fp32.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            return self.lm_head(hidden_fp32).float()  # (..., V)

    def forward(
        self,
        hidden_states: Tensor,
        target_ids: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Project ``hidden_states`` and compute ``float32`` log-probabilities."""
        # Step 1: upcast hidden states to float32 before projection.
        hidden_fp32 = hidden_states.float()  # (..., D)
        # Step 2: run LM-head linear projection and log_softmax in strict float32.
        logits_fp32 = self._project_fp32(hidden_fp32)  # (..., V)
        log_probs_fp32 = F.log_softmax(logits_fp32, dim=-1)  # (..., V)
        outputs: dict[str, Tensor] = {
            "logits": logits_fp32,
            "log_probs": log_probs_fp32,
        }
        # Step 3: optionally gather exact float32 token log-probs for target token IDs.
        if target_ids is not None:
            if target_ids.shape != hidden_states.shape[:-1]:
                raise ValueError(
                    f"Shape mismatch: target_ids={tuple(target_ids.shape)}, "
                    f"expected {tuple(hidden_states.shape[:-1])}."
                )
            index = target_ids.long().unsqueeze(-1)  # (..., 1)
            gathered = log_probs_fp32.gather(dim=-1, index=index)  # (..., 1)
            outputs["token_log_probs"] = gathered.squeeze(-1)  # (...)
        return outputs
