"""Thread-safe wrapper around ``tokenizers.Tokenizer`` enforcing Helion special-token safety."""

import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from helion.data.tokenization.special_tokens import SpecialTokens


class HelionTokenizer:
    """Wraps a Rust ``tokenizers.Tokenizer`` with prompt-injection-safe encoding and chat format."""

    special_tokens: SpecialTokens

    def __init__(self, backend: Tokenizer, vocab_size: int) -> None:
        """Wrap ``backend`` and assert special tokens occupy ``[vocab_size-256, vocab_size-1]``."""
        self.special_tokens = SpecialTokens(vocab_size)
        actual_size = backend.get_vocab_size()
        if actual_size != vocab_size:
            raise ValueError(
                f"Backend vocab size ({actual_size}) does not match vocab_size ({vocab_size})."
            )
        for token_str in self.special_tokens.all_tokens:
            expected_id = self.special_tokens.id_of(token_str)
            actual_id = backend.token_to_id(token_str)
            if actual_id != expected_id:
                raise ValueError(
                    f"Special token '{token_str}' has ID {actual_id}, expected {expected_id}."
                )
        self._backend = backend
        self._lock = threading.Lock()

    @property
    def vocab_size(self) -> int:
        """Return total vocabulary size including the 256 special/reserved slots."""
        return self.special_tokens.vocab_size

    @property
    def eos_id(self) -> int:
        """Return the ID of ``<|endoftext|>``."""
        return self.special_tokens.eos_id

    @property
    def pad_id(self) -> int:
        """Return the ID of ``<|pad|>``."""
        return self.special_tokens.pad_id

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        """Encode ``text``. When ``allow_special=False``, literal special strings stay ordinary."""
        with self._lock:
            # In HF tokenizers, encode_special_tokens=True forces special strings through BPE.
            self._backend.encode_special_tokens = not allow_special
            ids = list(self._backend.encode(text, add_special_tokens=False).ids)
        return ids

    def encode_batch(self, texts: Sequence[str], allow_special: bool = False) -> list[list[int]]:
        """Batch-encode ``texts`` via the multi-threaded Rust backend."""
        if not texts:
            return []
        with self._lock:
            # In HF tokenizers, encode_special_tokens=True forces special strings through BPE.
            self._backend.encode_special_tokens = not allow_special
            encodings = self._backend.encode_batch(list(texts), add_special_tokens=False)
        return [list(enc.ids) for enc in encodings]

    def encode_special(self, name: str) -> int:
        """Return the exact integer ID for special token ``name``."""
        return self.special_tokens.id_of(name)

    def token_byte_lengths(self) -> list[int]:
        """Return exact UTF-8 byte length for every token ID (0 for special/reserved tokens)."""
        special_ids = {self.special_tokens.id_of(tok) for tok in self.special_tokens.all_tokens}
        dec_cfg = json.loads(self._backend.to_str()).get("decoder") or {}
        dec_type = dec_cfg.get("type")
        is_byte_level = dec_type == "ByteLevel" or (
            dec_type == "Sequence"
            and any(d.get("type") == "ByteLevel" for d in dec_cfg.get("decoders", ()))
        )
        lengths: list[int] = []
        for tid in range(self.vocab_size):
            if tid in special_ids:
                lengths.append(0)
            elif is_byte_level:
                tok_str = self._backend.id_to_token(tid)
                lengths.append(len(tok_str) if tok_str is not None else 0)
            else:
                decoded = self._backend.decode([tid], skip_special_tokens=True)
                lengths.append(len(decoded.encode("utf-8")))
        return lengths

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        """Decode token IDs back to UTF-8 text."""
        return str(self._backend.decode(ids, skip_special_tokens=skip_special_tokens))

    def render_chat(
        self,
        messages: list[dict[str, Any]],
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
    ) -> str:
        """Render chat messages using the single canonical ``<|im_start|>{role}\\n...`` template."""
        parts: list[str] = []
        for msg in messages:
            role = str(msg["role"])
            content = str(msg["content"])
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            if enable_thinking:
                parts.append("<|im_start|>assistant\n")
            else:
                parts.append("<|im_start|>assistant\n<think>\n</think>\n")
        return "".join(parts)

    def save(self, path: str | Path) -> None:
        """Save the underlying tokenizer JSON to ``path``."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._backend.save(str(target))

    @classmethod
    def load(cls, path: str | Path) -> "HelionTokenizer":
        """Load a ``HelionTokenizer`` from a saved ``tokenizer.json`` file."""
        backend = Tokenizer.from_file(str(path))
        return cls(backend=backend, vocab_size=backend.get_vocab_size())
