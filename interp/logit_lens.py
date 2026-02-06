"""Logit lens: what the model would predict if it had to answer at each layer.

For layer L (1..n_layer): p_L = softmax(unembed(h_L[pos])), where h_L is the residual stream
after block L and unembed is the model's final norm followed by its output layer. At the
last layer this is exactly the model's output distribution.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import torch.nn as nn

from interp.hooks import trace
from model.tokenizer import Tokenizer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TokenProb:
    id: int
    token: str
    prob: float


@dataclass(frozen=True)
class LensLayer:
    layer: int
    top: list[TokenProb]


@dataclass(frozen=True)
class LensResult:
    layers: list[LensLayer]
    target_id: int
    target: str
    target_prob_by_layer: list[float]


@torch.no_grad()
def lens_distributions(model: nn.Module, tok: Tokenizer, token_ids: list[int], position: int) -> torch.Tensor:
    """(n_layer, vocab) probabilities at `position` (index into token_ids, which exclude BOS).

    The vocabulary is cut to the tokenizer's size: padded embedding rows are never real tokens.
    """
    if not 0 <= position < len(token_ids):
        raise IndexError(f"position must be 0..{len(token_ids) - 1}, got {position}")
    ids = torch.tensor([tok.with_bos(token_ids)], device=next(model.parameters()).device)
    with trace(model) as t:
        model(ids)
    n_layer = model.config.n_layer
    rows = torch.stack([t.residual(layer)[0, position + 1] for layer in range(1, n_layer + 1)])
    logits = model.unembed(rows)[:, : tok.vocab_size]
    return torch.softmax(logits.float(), dim=-1)


def logit_lens(model: nn.Module, tok: Tokenizer, token_ids: list[int], position: int, top_k: int = 5) -> LensResult:
    """Top-k tokens per layer, plus the target token's probability at every layer.

    The target is the actual next token if there is one; at the last position it is the
    final layer's top-1 guess.
    """
    probs = lens_distributions(model, tok, token_ids, position)
    top = torch.topk(probs, top_k, dim=-1)
    layers = [
        LensLayer(
            layer=i + 1,
            top=[TokenProb(int(t), tok.token_text(int(t)), float(p)) for p, t in zip(top.values[i], top.indices[i])],
        )
        for i in range(probs.size(0))
    ]
    if position + 1 < len(token_ids):
        target_id = int(token_ids[position + 1])
    else:
        target_id = int(top.indices[-1, 0])
    return LensResult(
        layers=layers,
        target_id=target_id,
        target=tok.token_text(target_id),
        target_prob_by_layer=[float(p) for p in probs[:, target_id]],
    )


def first_top1_layer(model: nn.Module, tok: Tokenizer, token_ids: list[int], answer_id: int) -> int | None:
    """The first layer (1-indexed) whose lens top-1 at the last position is `answer_id`."""
    probs = lens_distributions(model, tok, token_ids, len(token_ids) - 1)
    hits = (probs.argmax(dim=-1) == answer_id).nonzero()
    return int(hits[0, 0]) + 1 if hits.numel() else None
