"""Factual recall through the logit lens, on the 20 prompts in data/factual_prompts.json.

For each prompt: is the answer's first token the model's top-1 guess at the last layer,
and at which layer does it first become the top-1 lens guess? The "layer" metric
averages that first layer over the prompts the model gets right.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn as nn

from interp.induction import fingerprint
from interp.logit_lens import lens_distributions
from model.convert_openai import cache_root
from model.tokenizer import Tokenizer

logger = logging.getLogger(__name__)

PROMPTS_PATH = Path(__file__).resolve().parent.parent / "data" / "factual_prompts.json"
CACHE_VERSION = 1


@dataclass(frozen=True)
class FactScores:
    known: int  # answer is the final layer's top-1
    total: int
    mean_first_layer: float | None  # over known facts; 1-indexed
    n_layer: int


@lru_cache(maxsize=1)
def factual_prompts() -> list[dict[str, str]]:
    return json.loads(PROMPTS_PATH.read_text())


@torch.no_grad()
def compute_fact_scores(model: nn.Module, tok: Tokenizer) -> FactScores:
    known_layers: list[int] = []
    for item in factual_prompts():
        ids = tok.encode(item["prompt"])
        answer = tok.encode(item["answer"])[0]
        top1 = lens_distributions(model, tok, ids, len(ids) - 1).argmax(dim=-1).tolist()
        if top1[-1] == answer:
            known_layers.append(top1.index(answer) + 1)
    total = len(factual_prompts())
    mean = round(sum(known_layers) / len(known_layers), 2) if known_layers else None
    return FactScores(known=len(known_layers), total=total, mean_first_layer=mean, n_layer=model.config.n_layer)


def fact_scores(model: nn.Module, tok: Tokenizer, model_id: str, cache_dir: str | os.PathLike | None = None) -> FactScores:
    """Scores for `model_id`, computed once and cached as JSON (keyed by a weights fingerprint)."""
    base = (Path(cache_dir) if cache_dir is not None else cache_root()) / "facts"
    path = base / f"{model_id}.json"
    fp = fingerprint(model)
    if path.exists():
        try:
            data = json.loads(path.read_text())
            if data.get("version") == CACHE_VERSION and data.get("fingerprint") == fp:
                return FactScores(**data["scores"])
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            logger.warning(f"ignoring unreadable facts cache {path}: {exc}")
    result = compute_fact_scores(model, tok)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"version": CACHE_VERSION, "fingerprint": fp, "scores": asdict(result)}))
        os.replace(tmp, path)
    except OSError as exc:
        logger.warning(f"could not write facts cache {path}: {exc}")
    logger.info(f"facts for {model_id}: {result.known}/{result.total} known, first layer ~{result.mean_first_layer}")
    return result
