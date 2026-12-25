"""Fill-in-the-Middle (FIM) text formatter for code pretraining documents."""

import random

from helion.core.registry import PROCESSORS


@PROCESSORS.register("fim_formatter")
class FimFormatter:
    """Randomly reorders code documents into standard PSM or SPM FIM format.

    Follows the Bavarian et al. (2022) sentinel orderings:
    - PSM: ``<prefix> + prefix + <suffix> + suffix + <middle> + middle``
    - SPM: ``<prefix> + <suffix> + suffix + <middle> + prefix + middle``
    """

    def __init__(
        self,
        fim_rate: float = 0.5,
        spm_rate: float = 0.5,
        prefix_token: str = "<|fim_prefix|>",
        middle_token: str = "<|fim_middle|>",
        suffix_token: str = "<|fim_suffix|>",
        seed: int = 42,
    ) -> None:
        """Validate FIM/SPM probabilities and initialize the seeded RNG."""
        if not 0.0 <= fim_rate <= 1.0:
            raise ValueError(f"fim_rate must be in [0.0, 1.0], got {fim_rate}.")
        if not 0.0 <= spm_rate <= 1.0:
            raise ValueError(f"spm_rate must be in [0.0, 1.0], got {spm_rate}.")
        self.fim_rate = fim_rate
        self.spm_rate = spm_rate
        self.prefix_token = prefix_token
        self.middle_token = middle_token
        self.suffix_token = suffix_token
        self.seed = seed
        self._rng = random.Random(seed)

    def format(self, text: str, domain: str = "code") -> str:
        """Return ``text`` reformatted as PSM or SPM FIM when eligible, else unchanged.

        Only transforms when ``domain == "code"``, ``len(text) >= 3``, and a uniform
        RNG draw falls below ``self.fim_rate``. Uses two distinct cut points
        ``0 < i < j < len(text)``.
        """
        if domain != "code" or len(text) < 3:
            return text
        if self._rng.random() >= self.fim_rate:
            return text

        i, j = sorted(self._rng.sample(range(1, len(text)), 2))
        prefix = text[:i]
        middle = text[i:j]
        suffix = text[j:]

        if self._rng.random() < self.spm_rate:
            return (
                f"{self.prefix_token}{self.suffix_token}{suffix}"
                f"{self.middle_token}{prefix}{middle}"
            )
        return (
            f"{self.prefix_token}{prefix}{self.suffix_token}{suffix}"
            f"{self.middle_token}{middle}"
        )
