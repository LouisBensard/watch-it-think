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
def residual_stack(model: nn.Module, tok: Tokenizer, token_ids: list[int]) -> torch.Tensor:
    """(n_layer, T+1, d_model): the residual after every block at every position, BOS at 0.

    Attention is causal, so the rows for a prefix of `token_ids` are the rows of that prefix:
    one stack serves the lens at every position (the API caches it per sequence).
    """
    ids = torch.tensor([tok.with_bos(token_ids)], device=next(model.parameters()).device)
    with trace(model) as t:
        model(ids)
    return torch.stack([t.residual(layer)[0] for layer in range(1, model.config.n_layer + 1)])


@torch.no_grad()
def lens_distributions(
    model: nn.Module,
    tok: Tokenizer,
    token_ids: list[int],
    position: int,
    resid: torch.Tensor | None = None,
) -> torch.Tensor:
    """(n_layer, vocab) probabilities at `position` (index into token_ids, which exclude BOS).

    `resid` is a `residual_stack` for token_ids or any longer sequence starting with them.
    The vocabulary is cut to the tokenizer's size: padded embedding rows are never real tokens.
    """
    if not 0 <= position < len(token_ids):
        raise IndexError(f"position must be 0..{len(token_ids) - 1}, got {position}")
    if resid is None:
        resid = residual_stack(model, tok, token_ids[: position + 1])
    logits = model.unembed(resid[:, position + 1])[:, : tok.vocab_size]
    return torch.softmax(logits.float(), dim=-1)


def logit_lens(
    model: nn.Module,
    tok: Tokenizer,
    token_ids: list[int],
    position: int,
    top_k: int = 5,
    resid: torch.Tensor | None = None,
    follow_model: bool = False,
) -> LensResult:
    """Top-k tokens per layer, plus the target token's probability at every layer.

    The target is the actual next token if there is one; at the last position, or with
    `follow_model` (used when the next token was sampled), it is the final layer's top-1.
    """
    probs = lens_distributions(model, tok, token_ids, position, resid)
    top = torch.topk(probs, top_k, dim=-1)
    layers = [
        LensLayer(
            layer=i + 1,
            top=[TokenProb(int(t), tok.token_text(int(t)), float(p)) for p, t in zip(top.values[i], top.indices[i])],
        )
        for i in range(probs.size(0))
    ]
    if position + 1 < len(token_ids) and not follow_model:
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
