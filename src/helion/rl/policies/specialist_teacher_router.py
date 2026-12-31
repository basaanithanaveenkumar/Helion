"""Domain-specialist frozen teacher router for Multi-Domain OPD (MOPD)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class SpecialistTeacherRouter:
    """Routes domain-tagged student rollouts to frozen domain-specialist teachers."""

    def __init__(self, teachers: dict[str, nn.Module]) -> None:
        """Register and freeze a non-empty mapping of domain names to teachers."""
        if not teachers:
            raise ValueError("teachers mapping must be non-empty.")
        self._teachers: dict[str, nn.Module] = {}
        for domain, teacher in teachers.items():
            teacher.eval()
            teacher.requires_grad_(False)
            self._teachers[domain] = teacher

    @property
    def domains(self) -> tuple[str, ...]:
        """Return registered specialist domain names in insertion order."""
        return tuple(self._teachers.keys())

    def _get_teacher(self, domain: str) -> nn.Module:
        """Return the frozen teacher for ``domain`` or raise ``KeyError``."""
        if domain not in self._teachers:
            available = ", ".join(self._teachers.keys())
            raise KeyError(f"Unknown teacher domain {domain!r}. Available: [{available}].")
        return self._teachers[domain]

    def route_logits(self, domain: str, input_ids: Tensor) -> Tensor:
        """Run the frozen teacher for ``domain`` and return logits ``(B, T, V)``."""
        teacher = self._get_teacher(domain)
        with torch.no_grad():
            logits = teacher(input_ids)  # (B, T, V)
        if isinstance(logits, dict):
            logits = logits["logits"]  # (B, T, V)
        return logits.detach()  # (B, T, V)

    def route_log_probs(
        self,
        domain: str,
        input_ids: Tensor,
        target_ids: Tensor,
        temperature: float = 1.0,
    ) -> Tensor:
        """Return teacher token log-probs ``(B, T)`` gathered at ``target_ids``."""
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")
        logits = self.route_logits(domain, input_ids)  # (B, T, V)
        scaled = logits / temperature  # (B, T, V)
        log_probs = F.log_softmax(scaled, dim=-1)  # (B, T, V)
        index = target_ids.unsqueeze(-1)  # (B, T, 1)
        return log_probs.gather(dim=-1, index=index).squeeze(-1)  # (B, T)
