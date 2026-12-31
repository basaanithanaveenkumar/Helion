"""Soft overlong reward shaping from DAPO (Eq. 13)."""

from torch import Tensor


class OverlongRewardShaper:
    """Applies DAPO's linear buffer penalty to long or truncated rollouts."""

    def __init__(
        self,
        max_len: int = 4096,
        buffer_len: int = 512,
        penalty_factor: float = 1.0,
    ) -> None:
        """Configure max length, buffer width, and maximum penalty magnitude."""
        if isinstance(max_len, bool) or max_len < 1:
            raise ValueError(f"max_len must be an int >= 1, got {max_len!r}.")
        if isinstance(buffer_len, bool) or buffer_len < 1 or buffer_len > max_len:
            raise ValueError(
                f"buffer_len must satisfy 1 <= buffer_len <= max_len ({max_len}), "
                f"got {buffer_len!r}."
            )
        if isinstance(penalty_factor, bool) or penalty_factor < 0.0:
            raise ValueError(f"penalty_factor must be >= 0.0, got {penalty_factor!r}.")
        self.max_len = int(max_len)
        self.buffer_len = int(buffer_len)
        self.penalty_factor = float(penalty_factor)

    def shape(self, rewards: Tensor, lengths: Tensor) -> dict[str, Tensor]:
        """Shape scalar rewards according to response lengths (DAPO Eq. 13).

        Returns dict with ``shaped_rewards``, ``overlong_penalties``,
        ``buffer_hit_frac``, and ``truncated_frac``.
        """
        if rewards.shape != lengths.shape:
            raise ValueError(
                f"Shape mismatch: rewards={tuple(rewards.shape)}, lengths={tuple(lengths.shape)}."
            )
        lengths_f = lengths.to(dtype=rewards.dtype, device=rewards.device)  # (...)
        if bool((lengths_f < 0).any().item()):
            raise ValueError("Response lengths must be non-negative.")

        buffer_start = float(self.max_len - self.buffer_len)
        excess = lengths_f - buffer_start  # (...)
        ramp = -(excess / float(self.buffer_len)) * self.penalty_factor  # (...)
        # Clamp into [-penalty_factor, 0]: 0 below buffer, linear inside, capped past max_len.
        penalties = ramp.clamp(min=-self.penalty_factor, max=0.0)  # (...)
        shaped_rewards = rewards + penalties  # (...)

        in_buffer = (lengths_f > buffer_start) & (lengths_f <= float(self.max_len))  # (...)
        is_truncated = lengths_f > float(self.max_len)  # (...)
        if rewards.numel() > 0:
            buffer_hit_frac = in_buffer.to(rewards.dtype).mean()  # ()
            truncated_frac = is_truncated.to(rewards.dtype).mean()  # ()
        else:
            buffer_hit_frac = rewards.new_zeros(())  # ()
            truncated_frac = rewards.new_zeros(())  # ()
        return {
            "shaped_rewards": shaped_rewards,
            "overlong_penalties": penalties,
            "buffer_hit_frac": buffer_hit_frac,
            "truncated_frac": truncated_frac,
        }
