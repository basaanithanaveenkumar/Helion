"""Contiguous special and reserved token registry placed at the tail of the vocabulary."""


class SpecialTokens:
    """Manages the contiguous 256-slot special token block at IDs [vocab_size-256, vocab_size-1].

    Contains no ``<|unk|>`` and no BOS token. ``<|endoftext|>`` and ``<|pad|>`` are separate IDs.
    """

    NUM_RESERVED_SLOTS: int = 256
    NAMED_TOKENS: tuple[str, ...] = (
        "<|endoftext|>",
        "<|pad|>",
        "<|fim_prefix|>",
        "<|fim_middle|>",
        "<|fim_suffix|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<|doc_start|>",
        "<|doc_end|>",
        "<|code_start|>",
        "<|code_end|>",
        "<|image_start|>",
        "<|image_end|>",
        "<|image|>",
        "<|audio_start|>",
        "<|audio_end|>",
        "<|audio|>",
    )

    vocab_size: int
    first_special_id: int

    def __init__(self, vocab_size: int = 65536) -> None:
        """Validate ``vocab_size >= 512`` and precompute exact token-to-ID mappings."""
        min_vocab = self.NUM_RESERVED_SLOTS + 256
        if vocab_size < min_vocab:
            raise ValueError(
                f"vocab_size must be >= {min_vocab} (256 bytes + 256 specials), got {vocab_size}."
            )
        self.vocab_size = vocab_size
        self.first_special_id = vocab_size - self.NUM_RESERVED_SLOTS
        num_extra = self.NUM_RESERVED_SLOTS - len(self.NAMED_TOKENS)
        reserved = tuple(f"<|reserved_{idx}|>" for idx in range(num_extra))
        self._all_tokens: tuple[str, ...] = self.NAMED_TOKENS + reserved
        self._token_to_id: dict[str, int] = {
            tok: self.first_special_id + idx for idx, tok in enumerate(self._all_tokens)
        }

    @property
    def all_tokens(self) -> tuple[str, ...]:
        """Return all 256 special and reserved token strings in ID order."""
        return self._all_tokens

    def is_special(self, token_id: int) -> bool:
        """Return True iff ``token_id`` lies in the contiguous special block."""
        return self.first_special_id <= token_id < self.vocab_size

    def id_of(self, name: str) -> int:
        """Return the integer ID of special token ``name``; raise KeyError if unknown."""
        if name not in self._token_to_id:
            raise KeyError(f"Unknown special token '{name}'.")
        return self._token_to_id[name]

    @property
    def eos_id(self) -> int:
        """Return the ID of ``<|endoftext|>``."""
        return self._token_to_id["<|endoftext|>"]

    @property
    def pad_id(self) -> int:
        """Return the ID of ``<|pad|>``."""
        return self._token_to_id["<|pad|>"]
