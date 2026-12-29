"""EMA-based difficulty curriculum filtering saturated prompts during RLVR."""

from typing import Any


class DifficultyCurriculum:
    """Tracks per-prompt pass rates and retains prompts in ``[min_rate, max_rate]``."""

    def __init__(
        self,
        min_rate: float = 0.1,
        max_rate: float = 0.9,
        ema_alpha: float = 0.2,
    ) -> None:
        """Configure pass-rate acceptance band and exponential moving average decay."""
        if not (0.0 <= min_rate < max_rate <= 1.0):
            raise ValueError(
                f"Expected 0.0 <= min_rate < max_rate <= 1.0, got [{min_rate}, {max_rate}]."
            )
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}.")
        self.min_rate = float(min_rate)
        self.max_rate = float(max_rate)
        self.ema_alpha = float(ema_alpha)
        self.pass_rates: dict[str, float] = {}

    def update(self, prompt_id: str, pass_rate: float) -> float:
        """Update and return the EMA pass rate for ``prompt_id``."""
        clamped = min(1.0, max(0.0, float(pass_rate)))
        if prompt_id not in self.pass_rates:
            self.pass_rates[prompt_id] = clamped
        else:
            prev = self.pass_rates[prompt_id]
            self.pass_rates[prompt_id] = (1.0 - self.ema_alpha) * prev + self.ema_alpha * clamped
        return self.pass_rates[prompt_id]

    def should_keep(self, prompt_id: str) -> bool:
        """Return True for unseen prompts or prompts whose EMA pass rate is in-band."""
        if prompt_id not in self.pass_rates:
            return True
        rate = self.pass_rates[prompt_id]
        return self.min_rate <= rate <= self.max_rate

    def filter_prompts(self, prompt_ids: list[str]) -> list[str]:
        """Filter ``prompt_ids`` to the informative band; keep all if none would survive."""
        kept = [pid for pid in prompt_ids if self.should_keep(pid)]
        return kept if kept else list(prompt_ids)

    def state_dict(self) -> dict[str, Any]:
        """Return serializable curriculum state."""
        return {"pass_rates": dict(self.pass_rates)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore curriculum pass-rate table from ``state``."""
        rates = state.get("pass_rates", {})
        self.pass_rates = {str(k): float(v) for k, v in rates.items()}
