"""Two-stage SuperBPE tokenizer trainer (optional alternative to default BPE)."""

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from helion.core.registry import TOKENIZERS
from helion.data.tokenization.bpe_trainer import BpeTrainer
from helion.data.tokenization.helion_tokenizer import HelionTokenizer
from helion.data.tokenization.merge_continuation import MergeContinuation
from helion.data.tokenization.pretokenizer_rules import build_pretokenizer
from helion.data.tokenization.special_tokens import SpecialTokens


@TOKENIZERS.register("super_bpe")
class SuperBpeTrainer(BpeTrainer):
    """Trains Stage 1 regular BPE up to ``transition_vocab_size``, then Stage 2 cross-space BPE."""

    def __init__(
        self,
        vocab_size: int = 65536,
        transition_vocab_size: int | None = None,
        min_frequency: int = 2,
        seed: int = 42,
        stage2_max_bytes: int = 52_428_800,
    ) -> None:
        """Validate vocab sizes and SuperBPE transition point."""
        super().__init__(vocab_size=vocab_size, min_frequency=min_frequency, seed=seed)
        min_vocab = SpecialTokens.NUM_RESERVED_SLOTS + 256
        if transition_vocab_size is None:
            stage1_regular = max(256, int(self.regular_vocab_size * 0.8))
            self.transition_vocab_size = stage1_regular + SpecialTokens.NUM_RESERVED_SLOTS
        else:
            if not min_vocab < transition_vocab_size < vocab_size:
                raise ValueError(
                    f"transition_vocab_size ({transition_vocab_size}) must be strictly in "
                    f"({min_vocab}, {vocab_size})."
                )
            self.transition_vocab_size = transition_vocab_size
            stage1_regular = transition_vocab_size - SpecialTokens.NUM_RESERVED_SLOTS
        self._stage1_regular_vocab_size = stage1_regular
        self.stage2_max_bytes = stage2_max_bytes

    def _segment_for_stage2(
        self,
        stage1_backend: Tokenizer,
        texts: list[str],
    ) -> list[list[str]]:
        """Pre-tokenize with Stage 2 regex (preserving spaces) and encode via Stage 1 BPE."""
        stage2_pretok = build_pretokenizer(super_bpe_stage2=True)
        chunks: list[list[str]] = []
        for text in texts:
            for piece, _ in stage2_pretok.pre_tokenize_str(text):
                # Re-encode through stage 1 backend by splitting on stage1 tokens.
                encoded = stage1_backend.encode(piece, add_special_tokens=False)
                if encoded.tokens:
                    chunks.append(list(encoded.tokens))
        return chunks

    def train(
        self,
        texts: Iterable[str],
        output_dir: str | Path | None = None,
    ) -> tuple[HelionTokenizer, dict[str, Any]]:
        """Train two-stage SuperBPE tokenizer and return ``(tokenizer, manifest)``."""
        hasher = hashlib.sha256()
        buffered: list[str] = []
        for text in texts:
            hasher.update(text.encode("utf-8"))
            buffered.append(text)
        # Stage 1: train standard whitespace-respecting BPE up to transition_vocab_size.
        stage1 = Tokenizer(models.BPE())
        stage1.pre_tokenizer = build_pretokenizer(super_bpe_stage2=False)
        stage1.decoder = decoders.ByteLevel()
        tr = trainers.BpeTrainer(
            vocab_size=self._stage1_regular_vocab_size,
            min_frequency=self.min_frequency,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        stage1.train_from_iterator(buffered, trainer=tr)
        vocab1, merges1 = self._extract_model_tables(stage1)
        # Stage 2: continue merges across whitespace boundaries deterministically.
        stage1_no_pretok = Tokenizer(models.BPE(vocab=vocab1, merges=merges1))
        chunks = self._segment_for_stage2(stage1_no_pretok, buffered)
        continuation = MergeContinuation(
            initial_vocab=vocab1,
            initial_merges=merges1,
            target_regular_vocab_size=self.regular_vocab_size,
            min_frequency=self.min_frequency,
            stage2_max_bytes=self.stage2_max_bytes,
        )
        vocab2, merges2 = continuation.run(chunks)
        tokenizer, unfilled = self._finalize_tokenizer(vocab2, merges2, super_bpe_stage2=True)
        manifest: dict[str, Any] = {
            "tokenizer_type": "super_bpe",
            "vocab_size": self.vocab_size,
            "regular_vocab_size": self.regular_vocab_size,
            "transition_vocab_size": self.transition_vocab_size,
            "stage1_vocab_learned": len(vocab1),
            "stage2_merges_added": len(merges2) - len(merges1),
            "unfilled_slots": unfilled,
            "min_frequency": self.min_frequency,
            "seed": self.seed,
            "stage2_max_bytes": self.stage2_max_bytes,
            "num_texts": len(buffered),
            "data_hash": hasher.hexdigest(),
            "special_slots": SpecialTokens.NUM_RESERVED_SLOTS,
        }
        if output_dir is not None:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            tokenizer.save(out_path / "tokenizer.json")
            (out_path / "manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )
        return tokenizer, manifest
