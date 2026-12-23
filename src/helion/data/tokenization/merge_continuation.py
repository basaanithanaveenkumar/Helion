"""Deterministic pure-Python BPE merge continuation for SuperBPE Stage 2."""

from collections import Counter
from collections.abc import Iterable


class MergeContinuation:
    """Continues BPE merges from a stage-1 vocab/merges table without whitespace splitting."""

    def __init__(
        self,
        initial_vocab: dict[str, int],
        initial_merges: list[tuple[str, str]],
        target_regular_vocab_size: int,
        min_frequency: int = 2,
        stage2_max_bytes: int = 52_428_800,
    ) -> None:
        """Configure deterministic merge continuation capped at ``stage2_max_bytes``."""
        if target_regular_vocab_size < len(initial_vocab):
            raise ValueError(
                f"target_regular_vocab_size ({target_regular_vocab_size}) "
                f"must be >= initial_vocab size ({len(initial_vocab)})."
            )
        if min_frequency < 1:
            raise ValueError(f"min_frequency must be >= 1, got {min_frequency}.")
        if stage2_max_bytes < 1:
            raise ValueError(f"stage2_max_bytes must be >= 1, got {stage2_max_bytes}.")
        self.initial_vocab = dict(initial_vocab)
        self.initial_merges = list(initial_merges)
        self.target_regular_vocab_size = target_regular_vocab_size
        self.min_frequency = min_frequency
        self.stage2_max_bytes = stage2_max_bytes

    def _collect_word_counts(
        self,
        segmented_chunks: Iterable[list[str]],
    ) -> Counter[tuple[str, ...]]:
        """Count distinct token sequences up to the byte budget."""
        counts: Counter[tuple[str, ...]] = Counter()
        bytes_seen = 0
        for chunk in segmented_chunks:
            if len(chunk) < 2:
                continue
            chunk_bytes = sum(len(tok.encode("utf-8")) for tok in chunk)
            if bytes_seen + chunk_bytes > self.stage2_max_bytes and counts:
                break
            bytes_seen += chunk_bytes
            counts[tuple(chunk)] += 1
        return counts

    def _merge_sequence(
        self,
        seq: tuple[str, ...],
        pair: tuple[str, str],
        merged: str,
    ) -> tuple[str, ...]:
        """Replace all non-overlapping occurrences of ``pair`` in ``seq`` with ``merged``."""
        result: list[str] = []
        idx = 0
        length = len(seq)
        while idx < length:
            if idx + 1 < length and seq[idx] == pair[0] and seq[idx + 1] == pair[1]:
                result.append(merged)
                idx += 2
            else:
                result.append(seq[idx])
                idx += 1
        return tuple(result)

    def run(
        self,
        segmented_chunks: Iterable[list[str]],
    ) -> tuple[dict[str, int], list[tuple[str, str]]]:
        """Learn additional merges deterministically until reaching target regular vocab size."""
        vocab = dict(self.initial_vocab)
        merges = list(self.initial_merges)
        word_counts = self._collect_word_counts(segmented_chunks)
        next_id = max(vocab.values(), default=-1) + 1

        while len(vocab) < self.target_regular_vocab_size and word_counts:
            pair_counts: Counter[tuple[str, str]] = Counter()
            for seq, freq in word_counts.items():
                for idx in range(len(seq) - 1):
                    pair_counts[(seq[idx], seq[idx + 1])] += freq
            eligible = [
                (pair, freq) for pair, freq in pair_counts.items() if freq >= self.min_frequency
            ]
            if not eligible:
                break
            # Highest frequency first; deterministic lexicographic tie-break.
            best_pair, _ = min(eligible, key=lambda item: (-item[1], item[0][0], item[0][1]))
            merged_token = best_pair[0] + best_pair[1]
            merges.append(best_pair)
            if merged_token not in vocab:
                vocab[merged_token] = next_id
                next_id += 1
            updated: Counter[tuple[str, ...]] = Counter()
            for seq, freq in word_counts.items():
                updated[self._merge_sequence(seq, best_pair, merged_token)] += freq
            word_counts = updated
        return vocab, merges
