"""Induction-head scores.

For each of 8 seeds, build [bos] + R + R with R = 40 random token ids in [1000, 20000).
A head's score is its mean attention from each position i of the second copy to
position i − 40 + 1 (the token that followed the same token last time), averaged over
the seeds. Heads scoring ≥ 0.4 are induction heads.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

import torch.nn as nn

from interp.hooks import trace
from model.convert_openai import cache_root

logger = logging.getLogger(__name__)

SEQ_LEN = 40
N_SEEDS = 8
TOKEN_LOW, TOKEN_HIGH = 1000, 20000
THRESHOLD = 0.4
CACHE_VERSION = 2  # 2: BOS comes from the model's tokenizer


def fingerprint(model: nn.Module) -> str:
    """A cheap weights fingerprint, so a re-uploaded model doesn't reuse stale scores."""
    params = list(model.parameters())
    first, last = params[0].detach(), params[-1].detach()
    n = sum(p.numel() for p in params)
    return f"{n}:{float(first[:64].double().sum()):.8e}:{float(last.double().sum()):.8e}"


@dataclass(frozen=True)
class InductionScores:
    scores: list[list[float]]  # [layer][head], 0-indexed
    induction: list[str]  # "layer.head" names with score >= THRESHOLD, highest first


def repeated_sequence(seed: int) -> list[int]:
    """R + R (no BOS), with R = 40 token ids drawn uniformly from [1000, 20000)."""
    g = torch.Generator().manual_seed(seed)
    r = torch.randint(TOKEN_LOW, TOKEN_HIGH, (SEQ_LEN,), generator=g).tolist()
    return r + r


@torch.no_grad()
def compute_scores(model: nn.Module, bos_id: int) -> InductionScores:
    batch = torch.tensor([[bos_id, *repeated_sequence(seed)] for seed in range(N_SEEDS)])
    batch = batch.to(next(model.parameters()).device)
    with trace(model, residuals=False, attention=True) as t:
        model(batch)
    # Full-sequence indices: BOS at 0, first copy 1..40, second copy 41..80.
    queries = torch.arange(SEQ_LEN + 1, 2 * SEQ_LEN + 1)
    keys = queries - SEQ_LEN + 1
    scores = []
    for block in range(model.config.n_layer):
        att = t.attention(block).float()  # (B, n_head, T, T)
        per_head = att[:, :, queries, keys].mean(dim=(0, 2))  # (n_head,)
        scores.append([round(float(s), 4) for s in per_head])
    heads = [(s, f"{l}.{h}") for l, row in enumerate(scores) for h, s in enumerate(row) if s >= THRESHOLD]
    induction = [name for _, name in sorted(heads, key=lambda x: -x[0])]
    return InductionScores(scores=scores, induction=induction)


def cache_path(model_id: str, cache_dir: str | os.PathLike | None = None) -> Path:
    base = (Path(cache_dir) if cache_dir is not None else cache_root()) / "induction"
    return base / f"{model_id}.json"


def induction_scores(
    model: nn.Module, model_id: str, bos_id: int, cache_dir: str | os.PathLike | None = None
) -> InductionScores:
    """Scores for `model_id`, computed once and cached as JSON."""
    path = cache_path(model_id, cache_dir)
    if path.exists():
        try:
            data = json.loads(path.read_text())
            if data.get("version") == CACHE_VERSION and data.get("fingerprint") == fingerprint(model):
                return InductionScores(scores=data["scores"], induction=data["induction"])
            logger.info(f"ignoring stale induction cache {path}")
        except (OSError, json.JSONDecodeError, KeyError) as exc:
            logger.warning(f"ignoring unreadable induction cache {path}: {exc}")
    result = compute_scores(model, bos_id)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"version": CACHE_VERSION, "fingerprint": fingerprint(model), **asdict(result)}))
        os.replace(tmp, path)
    except OSError as exc:
        logger.warning(f"could not write induction cache {path}: {exc}")
    logger.info(f"induction scores for {model_id}: {len(result.induction)} heads >= {THRESHOLD}: {result.induction}")
    return result
