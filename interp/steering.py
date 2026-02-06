"""Activation steering with a difference-of-means direction.

d = mean(h_L | toward) − mean(h_L | away), with h_L the residual after block L, averaged
over every token position (BOS excluded) of every example sentence. During generation,
(strength / 8) × scale × d is added after block L at every position, for strength −8..+8.
`scale` is per model (default 2): the largest push is twice the gap between the two
concepts' average activations. (The original spec scaled by the mean residual norm; in
practice a few huge outlier dimensions dominate that norm, so steps were miscalibrated.)

Both texts are decoded greedily, so they differ only because of the added vector. With
temperature sampling the push was swamped by sampling noise at every strength we tried.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

import torch.nn as nn

from interp.hooks import Steer, trace
from model.tokenizer import Tokenizer

logger = logging.getLogger(__name__)

CONCEPTS_PATH = Path(__file__).resolve().parent.parent / "data" / "concepts.json"
MAX_STRENGTH = 8
DEFAULT_SCALE = 2.0
TEMPERATURE = 0.7  # irrelevant with TOP_K = 1, kept so callers can pass it through
TOP_K = 1  # greedy decoding

TEMPLATES = [
    "Let me tell you about {c}.",
    "Everything I know about {c} comes from",
    "Today's topic is {c}.",
    "I have always been fascinated by {c}.",
    "The most important thing about {c} is",
    "She spent the whole afternoon talking about {c}.",
    "Here is a short story about {c}:",
    "If you want to understand {c}, start with",
    "My favorite book is about {c}.",
    "We had a long discussion about {c} last night.",
    "A beginner's guide to {c}.",
    "Nothing reminds me of home quite like {c}.",
]


@dataclass(frozen=True)
class SteerResult:
    baseline: str
    steered: str


@lru_cache(maxsize=1)
def presets() -> dict[str, list[str]]:
    return json.loads(CONCEPTS_PATH.read_text())


def canonical_concept(concept: str) -> str:
    """The preset's name if `concept` names one (ignoring case and outer spaces), else the stripped text."""
    key = concept.strip().lower()
    for name in presets():
        if name.lower() == key:
            return name
    return concept.strip()


def concept_sentences(concept: str) -> list[str]:
    """The preset's 24 sentences if `concept` names one, else the 12 templates filled in."""
    key = concept.strip().lower()
    if not key:
        raise ValueError("concept must not be empty")
    for name, sentences in presets().items():
        if name.lower() == key:
            return sentences
    return [t.format(c=concept.strip()) for t in TEMPLATES]


@torch.no_grad()
def _layer_activations(model: nn.Module, tok: Tokenizer, sentences: list[str], layer: int) -> torch.Tensor:
    """(total tokens, d_model) residuals after block `layer`, BOS positions dropped."""
    device = next(model.parameters()).device
    rows = []
    with trace(model) as t:
        for sentence in sentences:
            ids = torch.tensor([tok.with_bos(tok.encode(sentence))], device=device)
            model(ids)
            rows.append(t.residual(layer)[0, 1:].float())
    return torch.cat(rows)


@torch.no_grad()
def steering_vector(model: nn.Module, tok: Tokenizer, toward: str, away: str, layer: int) -> tuple[torch.Tensor, float]:
    """Unit direction toward − away at `layer` (1-indexed), and the length of the difference."""
    if not 1 <= layer <= model.config.n_layer:
        raise ValueError(f"layer must be 1..{model.config.n_layer}, got {layer}")
    h_toward = _layer_activations(model, tok, concept_sentences(toward), layer)
    h_away = _layer_activations(model, tok, concept_sentences(away), layer)
    diff = h_toward.mean(dim=0) - h_away.mean(dim=0)
    norm = float(diff.norm())
    if norm == 0:
        raise ValueError("toward and away give the same mean activation")
    return diff / norm, norm


def generate_text(
    model: nn.Module,
    tok: Tokenizer,
    prompt_ids: list[int],
    max_new_tokens: int,
    seed: int,
    steer: Steer | None = None,
    temperature: float = TEMPERATURE,
) -> list[int]:
    """Sample a continuation of BOS + prompt with a fixed seed; returns the new token ids."""
    device = next(model.parameters()).device
    ids = torch.tensor([tok.with_bos(prompt_ids)], device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    with trace(model, residuals=False, steer=steer):
        return list(model.generate(ids, max_new_tokens, temperature=temperature, top_k=TOP_K, generator=generator))


def steer(
    model: nn.Module,
    tok: Tokenizer,
    prompt: str,
    toward: str,
    away: str,
    layer: int,
    strength: float,
    seed: int,
    max_new_tokens: int = 40,
    scale: float = DEFAULT_SCALE,
    vector: tuple[torch.Tensor, float] | None = None,
    baseline_ids: list[int] | None = None,
) -> SteerResult:
    """Baseline and steered continuations of `prompt`, sampled with the same seed.

    `vector` and `baseline_ids` let a caller pass a cached `steering_vector(...)` result
    and a cached baseline (which depends only on prompt, seed and max_new_tokens).
    """
    if not -MAX_STRENGTH <= strength <= MAX_STRENGTH:
        raise ValueError(f"strength must be in [-{MAX_STRENGTH}, {MAX_STRENGTH}], got {strength}")
    direction, diff_norm = vector if vector is not None else steering_vector(model, tok, toward, away, layer)
    prompt_ids = tok.encode(prompt)
    if baseline_ids is None:
        baseline_ids = generate_text(model, tok, prompt_ids, max_new_tokens, seed)
    # The hook runs even at strength 0 (it then adds an exact zero vector), so the
    # strength-0 equality test exercises the same code path as real steering.
    added = (strength / MAX_STRENGTH) * scale * diff_norm * direction
    steered = generate_text(model, tok, prompt_ids, max_new_tokens, seed, steer=Steer(layer=layer, vector=added))
    return SteerResult(baseline=tok.decode(baseline_ids), steered=tok.decode(steered))
