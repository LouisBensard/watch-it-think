"""Model registry: reads `models.yaml` and loads every model whose weights resolve."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml

from model.checkpoint import load_pretrained
from model.convert_openai import convert
from model.gpt import GPT

logger = logging.getLogger(__name__)

DEFAULT_REGISTRY = Path(__file__).resolve().parent.parent / "models.yaml"
_ENV_VAR = re.compile(r"\$\{([A-Z0-9_]+)\}")


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    source: str


@dataclass
class LoadedModel:
    spec: ModelSpec
    model: GPT


class UnresolvedSource(ValueError):
    pass


def expand_env(text: str) -> str:
    """Substitute ${VAR}; raise UnresolvedSource if a variable is unset or empty."""

    def sub(match: re.Match[str]) -> str:
        value = os.environ.get(match.group(1))
        if not value:
            raise UnresolvedSource(f"environment variable {match.group(1)} is not set")
        return value

    return _ENV_VAR.sub(sub, text)


def read_specs(path: str | os.PathLike = DEFAULT_REGISTRY) -> list[ModelSpec]:
    entries = yaml.safe_load(Path(path).read_text()) or []
    specs = [ModelSpec(id=str(e["id"]), label=str(e["label"]), source=str(e["source"])) for e in entries]
    ids = [s.id for s in specs]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate model ids in {path}: {ids}")
    return specs


def load_source(source: str, device: str | torch.device = "cpu") -> GPT:
    """Resolve one `source` string: `openai`, `hf:<repo>` or a local folder path."""
    if source == "openai":
        return load_pretrained(convert(), device=device)
    return load_pretrained(expand_env(source), device=device)


def load_models(
    path: str | os.PathLike = DEFAULT_REGISTRY, device: str | torch.device = "cpu"
) -> dict[str, LoadedModel]:
    """Load every model in the registry whose weights resolve; skip the rest with a log line."""
    specs = read_specs(path)
    loaded: dict[str, LoadedModel] = {}
    for spec in specs:
        try:
            loaded[spec.id] = LoadedModel(spec=spec, model=load_source(spec.source, device))
            logger.info(f"loaded model {spec.id} from {spec.source}")
        except Exception as exc:  # noqa: BLE001 - any failure means "not available yet"
            logger.warning(f"skipping model {spec.id} ({spec.source}): {type(exc).__name__}: {exc}")
    logger.info(f"loaded {len(loaded)} of {len(specs)} models: {list(loaded)}")
    return loaded
