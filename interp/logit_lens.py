"""Logit lens: what the model would predict if it had to answer at each layer.

For layer L (1..12): p_L = softmax(ln_f(h_L[pos]) · wteᵀ), where h_L is the residual stream
after block L. At layer 12 this is exactly the model's output distribution.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

from interp.hooks import trace
from interp.text import token_text, with_bos
from model.gpt import GPT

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
def lens_distributions(model: GPT, token_ids: list[int], position: int) -> torch.Tensor:
    """(n_layer, vocab) probabilities at `position` (index into token_ids, which exclude BOS)."""
    if not 0 <= position < len(token_ids):
        raise IndexError(f"position must be 0..{len(token_ids) - 1}, got {position}")
    ids = torch.tensor([with_bos(token_ids)], device=next(model.parameters()).device)
    with trace(model) as t:
        model(ids)
    vocab = model.config.vocab_size
    rows = [model.unembed(t.residual(layer)[0, position + 1])[:vocab] for layer in range(1, model.config.n_layer + 1)]
    return torch.softmax(torch.stack(rows).float(), dim=-1)


def logit_lens(model: GPT, token_ids: list[int], position: int, top_k: int = 5) -> LensResult:
    """Top-k tokens per layer, plus the target token's probability at every layer.

    The target is the actual next token if there is one; at the last position it is the
    final layer's top-1 guess.
    """
    probs = lens_distributions(model, token_ids, position)
    top = torch.topk(probs, top_k, dim=-1)
    layers = [
        LensLayer(
            layer=i + 1,
            top=[TokenProb(int(t), token_text(int(t)), float(p)) for p, t in zip(top.values[i], top.indices[i])],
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
        target=token_text(target_id),
        target_prob_by_layer=[float(p) for p in probs[:, target_id]],
    )


def first_top1_layer(model: GPT, token_ids: list[int], answer_id: int) -> int | None:
    """The first layer (1-indexed) whose lens top-1 at the last position is `answer_id`."""
    probs = lens_distributions(model, token_ids, len(token_ids) - 1)
    hits = (probs.argmax(dim=-1) == answer_id).nonzero()
    return int(hits[0, 0]) + 1 if hits.numel() else None
