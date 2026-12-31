"""Dense information-gain reward for RLP over parameterized lookahead horizon k."""

import torch
from torch import Tensor


class InfoGainReward:
    """Computes ``r^(i) = (S_pred^(i) - S_ema) - penalty * 1[truncated^(i)]``."""

    def __init__(
        self,
        truncation_penalty: float = 0.0,
        lookahead_k: int = 1,
    ) -> None:
        """Configure optional truncation penalty and expected lookahead horizon ``k``."""
        if isinstance(truncation_penalty, bool) or float(truncation_penalty) < 0.0:
            raise ValueError(f"truncation_penalty must be >= 0, got {truncation_penalty!r}.")
        if isinstance(lookahead_k, bool) or not isinstance(lookahead_k, int) or lookahead_k < 1:
            raise ValueError(f"lookahead_k must be an int >= 1, got {lookahead_k!r}.")
        self.truncation_penalty: float = float(truncation_penalty)
        self.lookahead_k: int = lookahead_k

    def _reduce_evidence(self, pred_lp: Tensor, ema_lp: Tensor) -> tuple[Tensor, Tensor]:
        """Validate and sum per-token log-probs over lookahead horizon ``k``."""
        if pred_lp.ndim == 1 and ema_lp.ndim == 0:
            return pred_lp.float(), ema_lp.float()
        if pred_lp.ndim == 2 and ema_lp.ndim == 1:
            if pred_lp.shape[1] != ema_lp.shape[0]:
                raise ValueError(
                    f"Lookahead mismatch: pred={tuple(pred_lp.shape)}, ema={tuple(ema_lp.shape)}."
                )
            if pred_lp.shape[1] != self.lookahead_k:
                raise ValueError(
                    f"Expected lookahead_k={self.lookahead_k}, got {pred_lp.shape[1]}."
                )
            return pred_lp.float().sum(dim=-1), ema_lp.float().sum(dim=-1)
        raise ValueError(
            f"Expected (G,) vs () or (G, k) vs (k,), got pred={tuple(pred_lp.shape)}, "
            f"ema={tuple(ema_lp.shape)}."
        )

    def compute(
        self,
        pred_log_probs: Tensor,
        ema_log_probs: Tensor,
        truncated: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute rewards and diagnostics for ``(G, k)``/``(k,)`` or ``(G,)``/``()``."""
        s_pred, s_ema = self._reduce_evidence(pred_log_probs, ema_log_probs)
        info_gain = s_pred - s_ema  # (G,)
        if truncated is not None:
            if truncated.shape != info_gain.shape:
                raise ValueError(
                    f"truncated shape {tuple(truncated.shape)} != rewards shape "
                    f"{tuple(info_gain.shape)}."
                )
            penalty = (
                truncated.to(dtype=info_gain.dtype, device=info_gain.device)
                * self.truncation_penalty
            )
            rewards = info_gain - penalty  # (G,)
        else:
            rewards = info_gain  # (G,)
        positive_gain_rate = (info_gain > 0).to(dtype=torch.float32).mean()  # ()
        return {
            "rewards": rewards,
            "info_gain": info_gain,
            "pred_log_prob": s_pred,
            "ema_log_prob": s_ema,
            "positive_gain_rate": positive_gain_rate,
        }
