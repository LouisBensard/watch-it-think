"""Attention pattern of one head, from the selected position back to every earlier one."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from interp.hooks import trace
from model.tokenizer import BOS_TEXT, Tokenizer


@dataclass(frozen=True)
class AttendedToken:
    text: str
    weight: float


@torch.no_grad()
def attention_pattern(model: nn.Module, tok: Tokenizer, token_ids: list[int]) -> torch.Tensor:
    """(n_layer, n_head, T+1, T+1) attention probabilities, BOS included at index 0."""
    ids = torch.tensor([tok.with_bos(token_ids)], device=next(model.parameters()).device)
    with trace(model, residuals=False, attention=True) as t:
        model(ids)
    return torch.stack([t.attention(i)[0] for i in range(model.config.n_layer)]).float()


def attention_from(
    model: nn.Module,
    tok: Tokenizer,
    token_ids: list[int],
    position: int,
    layer: int,
    head: int,
    pattern: torch.Tensor | None = None,
) -> list[AttendedToken]:
    """Attention from `position` (index into token_ids) to BOS and every token up to it.

    `layer` and `head` are 0-indexed. The first entry is BOS, shown as ⟨bos⟩. `pattern` is an
    `attention_pattern` for token_ids or any longer sequence starting with them (causal, so
    the rows up to `position` are the same).
    """
    cfg = model.config
    if not 0 <= position < len(token_ids):
        raise IndexError(f"position must be 0..{len(token_ids) - 1}, got {position}")
    if not (0 <= layer < cfg.n_layer and 0 <= head < cfg.n_head):
        raise IndexError(f"layer must be 0..{cfg.n_layer - 1} and head 0..{cfg.n_head - 1}")
    prefix = token_ids[: position + 1]
    if pattern is None:
        pattern = attention_pattern(model, tok, prefix)  # only the prefix matters (causal)
    row = pattern[layer, head, position + 1, : position + 2].float()
    texts = [BOS_TEXT, *(tok.token_text(t) for t in prefix)]
    return [AttendedToken(text, float(w)) for text, w in zip(texts, row)]
