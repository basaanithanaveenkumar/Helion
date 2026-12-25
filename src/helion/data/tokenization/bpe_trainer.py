"""Byte-level BPE tokenizer trainer registered as the default Helion tokenizer."""

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from loguru import logger
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers

from helion.core.registry import TOKENIZERS
from helion.data.tokenization.helion_tokenizer import HelionTokenizer
from helion.data.tokenization.pretokenizer_rules import STAGE1_PATTERN, build_pretokenizer
from helion.data.tokenization.special_tokens import SpecialTokens


@TOKENIZERS.register("bpe")
class BpeTrainer:
    """Trains a byte-level BPE tokenizer with 256 special/reserved slots at the tail."""

    def __init__(
        self,
        vocab_size: int = 65536,
        min_frequency: int = 2,
        seed: int = 42,
    ) -> None:
        """Validate ``vocab_size >= 512`` and training hyperparameters."""
        self.specials = SpecialTokens(vocab_size)
        if min_frequency < 1:
            raise ValueError(f"min_frequency must be >= 1, got {min_frequency}.")
        self.vocab_size = vocab_size
        self.regular_vocab_size = vocab_size - SpecialTokens.NUM_RESERVED_SLOTS
        self.min_frequency = min_frequency
        self.seed = seed

    def _finalize_tokenizer(
        self,
        vocab: dict[str, int],
        merges: list[tuple[str, str]],
        super_bpe_stage2: bool = False,
    ) -> tuple[HelionTokenizer, int]:
        """Pad unreachable regular slots if needed and attach the tail 256 special tokens."""
        padded_vocab = dict(vocab)
        unfilled = max(0, self.regular_vocab_size - len(padded_vocab))
        if unfilled > 0:
            logger.warning(
                "BPE learned {} regular tokens (< {}); padding {} unreachable slots.",
                len(padded_vocab),
                self.regular_vocab_size,
                unfilled,
            )
            start_id = len(padded_vocab)
            for idx in range(unfilled):
                padded_vocab[f"<|unused_{idx}|>"] = start_id + idx
        backend = Tokenizer(models.BPE(vocab=padded_vocab, merges=merges))
        backend.pre_tokenizer = build_pretokenizer(super_bpe_stage2=super_bpe_stage2)
        backend.decoder = decoders.ByteLevel()
        added = [
            AddedToken(
                tok, special=True, lstrip=False, rstrip=False, normalized=False, single_word=False
            )
            for tok in self.specials.all_tokens
        ]
        backend.add_special_tokens(added)
        return HelionTokenizer(backend=backend, vocab_size=self.vocab_size), unfilled

    def _extract_model_tables(
        self,
        backend: Tokenizer,
    ) -> tuple[dict[str, int], list[tuple[str, str]]]:
        """Extract raw vocab dict and pair-tuple merges from a trained backend."""
        model_json = json.loads(backend.to_str())["model"]
        vocab: dict[str, int] = dict(model_json["vocab"])
        merges: list[tuple[str, str]] = []
        for entry in model_json["merges"]:
            if isinstance(entry, list):
                merges.append((str(entry[0]), str(entry[1])))
            else:
                left, right = str(entry).split(" ", 1)
                merges.append((left, right))
        return vocab, merges

    def _save_bundle(
        self,
        tokenizer: HelionTokenizer,
        manifest: dict[str, Any],
        output_dir: str | Path | None,
    ) -> None:
        """Persist ``tokenizer.json`` and ``manifest.json`` when ``output_dir`` is set."""
        if output_dir is None:
            return
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        tokenizer.save(out_path / "tokenizer.json")
        (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def _buffer_and_hash(self, texts: Iterable[str]) -> tuple[list[str], str]:
        """Materialize ``texts`` while computing a SHA-256 hex digest."""
        hasher = hashlib.sha256()
        buffered: list[str] = []
        for text in texts:
            hasher.update(text.encode("utf-8"))
            buffered.append(text)
        return buffered, hasher.hexdigest()

    def train(
        self,
        texts: Iterable[str],
        output_dir: str | Path | None = None,
    ) -> tuple[HelionTokenizer, dict[str, Any]]:
        """Train from scratch on ``texts``, place specials in tail block, and optionally save."""
        buffered, data_hash = self._buffer_and_hash(texts)
        backend = Tokenizer(models.BPE())
        backend.pre_tokenizer = build_pretokenizer(super_bpe_stage2=False)
        backend.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=self.regular_vocab_size,
            min_frequency=self.min_frequency,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        backend.train_from_iterator(buffered, trainer=trainer)
        vocab, merges = self._extract_model_tables(backend)
        tokenizer, unfilled = self._finalize_tokenizer(vocab, merges, super_bpe_stage2=False)
        manifest: dict[str, Any] = {
            "tokenizer_type": "bpe", "vocab_size": self.vocab_size,
            "regular_vocab_size": self.regular_vocab_size, "unfilled_slots": unfilled,
            "min_frequency": self.min_frequency, "seed": self.seed,
            "num_texts": len(buffered), "data_hash": data_hash,
            "pretokenizer_pattern": STAGE1_PATTERN,
        }
        self._save_bundle(tokenizer, manifest, output_dir)
        return tokenizer, manifest
