"""Exact SHA-256 and 13-gram MinHash-lite duplicate detector."""

import hashlib
import re

import numpy as np

_PRIME = (1 << 61) - 1
_WORD_RE = re.compile(r"\w+")


class DuplicateDetector:
    """Detects exact and near-duplicate documents using SHA-256 and 13-gram MinHash-lite."""

    def __init__(
        self,
        ngram_size: int = 13,
        num_hashes: int = 32,
        jaccard_threshold: float = 0.8,
        seed: int = 42,
    ) -> None:
        """Initialize deterministic MinHash parameters."""
        if ngram_size < 1:
            raise ValueError(f"ngram_size must be >= 1, got {ngram_size}.")
        if num_hashes < 1:
            raise ValueError(f"num_hashes must be >= 1, got {num_hashes}.")
        if not 0.0 < jaccard_threshold <= 1.0:
            raise ValueError(f"jaccard_threshold must be in (0, 1], got {jaccard_threshold}.")
        self.ngram_size = ngram_size
        self.num_hashes = num_hashes
        self.jaccard_threshold = jaccard_threshold
        rng = np.random.default_rng(seed)
        self._a = rng.integers(1, _PRIME - 1, size=num_hashes, dtype=np.uint64)
        self._b = rng.integers(0, _PRIME - 1, size=num_hashes, dtype=np.uint64)
        self._seen_hashes: set[str] = set()
        self._signatures: list[np.ndarray] = []
        self._total = 0
        self._exact_dups = 0
        self._near_dups = 0

    def _compute_signature(self, text: str) -> np.ndarray | None:
        """Build a 13-gram MinHash signature vector, or None if text has fewer words."""
        words = _WORD_RE.findall(text.lower())
        if len(words) < self.ngram_size:
            return None
        shingle_hashes: list[int] = []
        for idx in range(len(words) - self.ngram_size + 1):
            shingle = " ".join(words[idx : idx + self.ngram_size]).encode("utf-8")
            digest = hashlib.blake2b(shingle, digest_size=8).digest()
            shingle_hashes.append(int.from_bytes(digest, "little") % _PRIME)
        vals = np.array(shingle_hashes, dtype=np.uint64)[:, None]  # (S, 1)
        hashed = (vals * self._a[None, :] + self._b[None, :]) % np.uint64(_PRIME)  # (S, K)
        return hashed.min(axis=0)  # (K,)

    def check(self, text: str) -> dict[str, bool]:
        """Check ``text`` and update internal seen state."""
        self._total += 1
        exact_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        is_exact = exact_hash in self._seen_hashes
        sig = self._compute_signature(text)
        is_near = False
        if not is_exact and sig is not None:
            for prev in self._signatures:
                sim = float(np.mean(prev == sig))
                if sim >= self.jaccard_threshold:
                    is_near = True
                    break
        if is_exact:
            self._exact_dups += 1
        elif is_near:
            self._near_dups += 1
        self._seen_hashes.add(exact_hash)
        if sig is not None and not is_exact:
            self._signatures.append(sig)
        return {
            "is_exact_duplicate": is_exact,
            "is_near_duplicate": is_near,
            "is_duplicate": is_exact or is_near,
        }

    def summary(self) -> dict[str, float]:
        """Return ``{"total", "exact_duplicates", "near_duplicates", "duplicate_rate"}``."""
        dups = self._exact_dups + self._near_dups
        return {
            "total": float(self._total),
            "exact_duplicates": float(self._exact_dups),
            "near_duplicates": float(self._near_dups),
            "duplicate_rate": dups / max(1, self._total),
        }
