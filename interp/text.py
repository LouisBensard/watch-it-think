"""Tokenisation helpers shared by the methods and the API.

Client-facing token id lists never include the beginning-of-sequence token; the methods
prepend it (`<|endoftext|>`, 50256) before running the model.
"""

from __future__ import annotations

from functools import lru_cache

import tiktoken

from model.gpt import EOT_TOKEN_ID

BOS_ID = EOT_TOKEN_ID
BOS_TEXT = "⟨bos⟩"


@lru_cache(maxsize=1)
def encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("gpt2")


def encode(text: str) -> list[int]:
    """GPT-2 BPE ids for `text`, without the BOS token. `<|endoftext|>` in text is literal."""
    return encoding().encode(text, disallowed_special=())


def with_bos(token_ids: list[int]) -> list[int]:
    return [BOS_ID, *token_ids]


def token_text(token_id: int) -> str:
    """Display text for one token (partial UTF-8 bytes become U+FFFD)."""
    return encoding().decode_single_token_bytes(token_id).decode("utf-8", errors="replace")


def decode(token_ids: list[int]) -> str:
    return encoding().decode(token_ids, errors="replace")
