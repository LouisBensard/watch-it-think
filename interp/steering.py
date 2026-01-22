"""Activation steering with a difference-of-means direction.

direction = normalize(mean(h_L | toward) − mean(h_L | away)), with h_L the residual after
block L, averaged over every token position (BOS excluded) of every example sentence.
During generation, (strength / 8) × r̄_L × direction is added after block L at every
position, where r̄_L is the mean residual norm at layer L over the same example tokens.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from interp.hooks import Steer, trace
from interp.text import decode, encode, with_bos
from model.gpt import GPT

logger = logging.getLogger(__name__)

CONCEPTS_PATH = Path(__file__).resolve().parent.parent / "data" / "concepts.json"
MAX_STRENGTH = 8
TEMPERATURE = 0.7
TOP_K = 50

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
def _layer_activations(model: GPT, sentences: list[str], layer: int) -> torch.Tensor:
    """(total tokens, d_model) residuals after block `layer`, BOS positions dropped."""
    device = next(model.parameters()).device
    rows = []
    with trace(model) as t:
        for sentence in sentences:
            ids = torch.tensor([with_bos(encode(sentence))], device=device)
            model(ids)
            rows.append(t.residual(layer)[0, 1:].float())
    return torch.cat(rows)


@torch.no_grad()
def steering_vector(model: GPT, toward: str, away: str, layer: int) -> tuple[torch.Tensor, float]:
    """Unit direction toward − away at `layer` (1-indexed), and the mean residual norm there."""
    if not 1 <= layer <= model.config.n_layer:
        raise ValueError(f"layer must be 1..{model.config.n_layer}, got {layer}")
    h_toward = _layer_activations(model, concept_sentences(toward), layer)
    h_away = _layer_activations(model, concept_sentences(away), layer)
    diff = h_toward.mean(dim=0) - h_away.mean(dim=0)
    norm = diff.norm()
    if norm == 0:
        raise ValueError("toward and away give the same mean activation")
    mean_norm = float(torch.cat((h_toward, h_away)).norm(dim=-1).mean())
    return diff / norm, mean_norm


def generate_text(
    model: GPT,
    prompt_ids: list[int],
    max_new_tokens: int,
    seed: int,
    steer: Steer | None = None,
    temperature: float = TEMPERATURE,
) -> list[int]:
    """Sample a continuation of BOS + prompt with a fixed seed; returns the new token ids."""
    device = next(model.parameters()).device
    ids = torch.tensor([with_bos(prompt_ids)], device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    with trace(model, residuals=False, steer=steer):
        return list(model.generate(ids, max_new_tokens, temperature=temperature, top_k=TOP_K, generator=generator))


def steer(
    model: GPT,
    prompt: str,
    toward: str,
    away: str,
    layer: int,
    strength: float,
    seed: int,
    max_new_tokens: int = 40,
    vector: tuple[torch.Tensor, float] | None = None,
    baseline_ids: list[int] | None = None,
) -> SteerResult:
    """Baseline and steered continuations of `prompt`, sampled with the same seed.

    `vector` and `baseline_ids` let a caller pass a cached `steering_vector(...)` result
    and a cached baseline (which depends only on prompt, seed and max_new_tokens).
    """
    if not -MAX_STRENGTH <= strength <= MAX_STRENGTH:
        raise ValueError(f"strength must be in [-{MAX_STRENGTH}, {MAX_STRENGTH}], got {strength}")
    direction, mean_norm = vector if vector is not None else steering_vector(model, toward, away, layer)
    prompt_ids = encode(prompt)
    baseline = baseline_ids if baseline_ids is not None else generate_text(model, prompt_ids, max_new_tokens, seed)
    # The hook runs even at strength 0 (it then adds an exact zero vector), so the
    # strength-0 equality test exercises the same code path as real steering.
    added = (strength / MAX_STRENGTH) * mean_norm * direction
    steered = generate_text(model, prompt_ids, max_new_tokens, seed, steer=Steer(layer=layer, vector=added))
    return SteerResult(baseline=decode(baseline), steered=decode(steered))
