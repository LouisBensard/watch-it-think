"""Tokenizers behind one small interface, so the methods and the API work for every model.

Client-facing token id lists never include the beginning-of-sequence token; the methods
prepend `bos_id` before running the model. For GPT-2 and Qwen3 that is `<|endoftext|>`.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import tiktoken

BOS_TEXT = "⟨bos⟩"


class Tokenizer:
    bos_id: int
    vocab_size: int  # ids in [0, vocab_size) are valid inputs

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        raise NotImplementedError

    def token_text(self, token_id: int) -> str:
        """Display text for one token (partial UTF-8 bytes become U+FFFD)."""
        raise NotImplementedError

    def with_bos(self, ids: list[int]) -> list[int]:
        return [self.bos_id, *ids]


class GPT2Tokenizer(Tokenizer):
    def __init__(self) -> None:
        self._enc = tiktoken.get_encoding("gpt2")
        self.bos_id = self._enc.eot_token  # 50256
        self.vocab_size = self._enc.n_vocab  # 50257

    def encode(self, text: str) -> list[int]:
        return self._enc.encode(text, disallowed_special=())

    def decode(self, ids: list[int]) -> str:
        return self._enc.decode(ids, errors="replace")

    def token_text(self, token_id: int) -> str:
        return self._enc.decode_single_token_bytes(token_id).decode("utf-8", errors="replace")


class HFTokenizer(Tokenizer):
    """A Hugging Face `tokenizer.json` (byte-level BPE for Qwen3), via the `tokenizers` library."""

    def __init__(self, path: str | Path, bos_token: str = "<|endoftext|>") -> None:
        from tokenizers import Tokenizer as _Tokenizer

        self._tok = _Tokenizer.from_file(str(path))
        bos = self._tok.token_to_id(bos_token)
        if bos is None:
            raise ValueError(f"{bos_token!r} is not in {path}")
        self.bos_id = bos
        self.vocab_size = self._tok.get_vocab_size(with_added_tokens=True)

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=False)

    def token_text(self, token_id: int) -> str:
        return self._tok.decode([token_id], skip_special_tokens=False)


@lru_cache(maxsize=1)
def gpt2_tokenizer() -> GPT2Tokenizer:
    return GPT2Tokenizer()
