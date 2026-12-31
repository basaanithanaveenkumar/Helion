"""Isotropic Gaussian latent-space explorer for LoopRPT (arXiv:2603.19714)."""

import math

import torch
from torch import Tensor


class LatentNoiseExplorer:
    """Samples ``G`` Gaussian-perturbed latent trajectories and scores exact log-probabilities."""

    def __init__(
        self,
        group_size: int = 8,
        noise_std: float = 0.05,
        seed: int = 42,
    ) -> None:
        """Validate ``group_size >= 2``, ``noise_std > 0``, and initialize seeded RNG."""
        if isinstance(group_size, bool) or int(group_size) < 2:
            raise ValueError(f"group_size must be >= 2, got {group_size!r}.")
        if isinstance(noise_std, bool) or float(noise_std) <= 0.0:
            raise ValueError(f"noise_std must be > 0, got {noise_std!r}.")
        if isinstance(seed, bool):
            raise ValueError(f"seed must be an int, not bool, got {seed!r}.")
        self.group_size = int(group_size)
        self.noise_std = float(noise_std)
        self.seed = int(seed)
        self._generators: dict[torch.device, torch.Generator] = {}

    def _get_generator(self, device: torch.device) -> torch.Generator:
        """Return a deterministic ``torch.Generator`` bound to ``device``."""
        gen = self._generators.get(device)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(self.seed)
            self._generators[device] = gen
        return gen

    def sample(self, hidden_state: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(perturbed, noise)`` with shape ``(G, B, T, D)`` from ``hidden_state``."""
        gen = self._get_generator(hidden_state.device)
        shape = (self.group_size, *hidden_state.shape)
        unit_noise = torch.randn(
            shape,
            generator=gen,
            device=hidden_state.device,
            dtype=hidden_state.dtype,
        )  # (G, B, T, D)
        noise = unit_noise * self.noise_std  # (G, B, T, D)
        perturbed = hidden_state.unsqueeze(0) + noise  # (G, B, T, D)
        return perturbed, noise

    def log_prob(
        self,
        perturbed: Tensor,
        mean: Tensor,
        std: float | None = None,
    ) -> Tensor:
        """Compute isotropic Gaussian log-density summed over the last dim ``D``."""
        s = self.noise_std if std is None else float(std)
        if isinstance(std, bool) or s <= 0.0:
            raise ValueError(f"std must be > 0, got {std!r}.")
        center = mean.unsqueeze(0) if mean.ndim == perturbed.ndim - 1 else mean  # (1|G, B, T, D)
        diff = (perturbed.float() - center.float()) / s  # (G, B, T, D)
        const = 2.0 * math.log(s) + math.log(2.0 * math.pi)
        per_dim = -0.5 * (diff * diff + const)  # (G, B, T, D)
        return per_dim.sum(dim=-1)  # (G, B, T)
