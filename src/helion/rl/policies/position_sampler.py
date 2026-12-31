"""Target position sampler for RLP rollouts (uniform or entropy top-k selection)."""

import math
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

PositionSamplerMode = Literal["uniform", "entropy_top_k"]


def _safe_entropy(logits: Tensor) -> Tensor:
    """Compute FP32 Shannon entropy avoiding ``0 * -inf = NaN`` in forward and backward."""
    log_probs = F.log_softmax(logits.float(), dim=-1)  # (..., V)
    probs = torch.exp(log_probs)  # (..., V)
    safe_lp = torch.where(probs > 0, log_probs, log_probs.new_zeros(()))  # (..., V)
    return -(probs * safe_lp).sum(dim=-1)  # (...)


class PositionSampler:
    """Selects ``M`` valid target positions ``1 <= t <= T - lookahead_k`` per sequence."""

    def __init__(
        self,
        mode: PositionSamplerMode = "entropy_top_k",
        entropy_top_frac: float = 0.2,
        seed: int = 42,
    ) -> None:
        """Configure sampling strategy, top-entropy pool fraction, and deterministic seed."""
        if mode not in ("uniform", "entropy_top_k"):
            raise ValueError(f"mode must be 'uniform' or 'entropy_top_k', got {mode!r}.")
        if isinstance(entropy_top_frac, bool) or not (0.0 < float(entropy_top_frac) <= 1.0):
            raise ValueError(f"entropy_top_frac must be in (0, 1], got {entropy_top_frac!r}.")
        self.mode: PositionSamplerMode = mode
        self.entropy_top_frac: float = float(entropy_top_frac)
        self._generator = torch.Generator(device="cpu").manual_seed(int(seed))

    def _select_from_pool(self, pool: Tensor, num_positions: int) -> Tensor:
        """Sample ``num_positions`` indices deterministically from a 1D pool tensor."""
        pool_size = pool.numel()
        if num_positions <= pool_size:
            perm = torch.randperm(pool_size, generator=self._generator)[:num_positions]
            return pool[perm]
        draws = torch.randint(0, pool_size, (num_positions,), generator=self._generator)
        return pool[draws]

    def _validate_sample_args(self, logits: Tensor, num_positions: int, lookahead_k: int) -> int:
        """Validate ``sample`` arguments and return ``valid_count``."""
        if logits.ndim != 3:
            raise ValueError(f"Expected 3D logits (B, T, V), got {tuple(logits.shape)}.")
        if num_positions < 1 or lookahead_k < 1:
            raise ValueError(
                f"num_positions ({num_positions}) and lookahead_k ({lookahead_k}) must be >= 1."
            )
        valid_count = int(logits.shape[1]) - lookahead_k
        if valid_count < 1:
            raise ValueError(f"seq_len ({logits.shape[1]}) must be > lookahead_k ({lookahead_k}).")
        if num_positions > valid_count:
            raise ValueError(
                f"num_positions ({num_positions}) exceeds valid count ({valid_count})."
            )
        return valid_count

    def sample(
        self,
        logits: Tensor,
        num_positions: int,
        lookahead_k: int = 1,
    ) -> dict[str, Tensor]:
        """Return ``{"positions": (B, M), "entropies": (B, M)}`` for valid target indices."""
        valid_count = self._validate_sample_args(logits, num_positions, lookahead_k)
        # Prediction for target t uses logits at t - 1, so t in [1, T - lookahead_k].
        entropies_all = _safe_entropy(logits[:, :valid_count, :])  # (B, N_valid)
        device = logits.device
        pos_rows: list[Tensor] = []
        ent_rows: list[Tensor] = []
        for b in range(logits.shape[0]):
            if self.mode == "uniform":
                pool = torch.arange(valid_count, dtype=torch.long)  # (N_valid,)
            else:
                pool_size = max(num_positions, math.ceil(valid_count * self.entropy_top_frac))
                pool = torch.topk(entropies_all[b].detach().cpu(), k=pool_size).indices.long()
            chosen_offset = self._select_from_pool(pool, num_positions).to(device)  # (M,)
            pos_rows.append(chosen_offset + 1)
            ent_rows.append(entropies_all[b, chosen_offset])
        return {
            "positions": torch.stack(pos_rows, dim=0),  # (B, M)
            "entropies": torch.stack(ent_rows, dim=0),  # (B, M)
        }
