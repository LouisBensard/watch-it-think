"""Model registry: reads `models.yaml` and loads every model whose weights resolve.

Sources:
  openai          OpenAI's GPT-2 small, converted to model/gpt.py's format
  hf:<repo>       a model/gpt.py checkpoint on the Hub (our trained GPT-2 models)
  qwen3:<repo>    a Qwen3 base checkpoint on the Hub (or a local folder), model/qwen3.py
  <folder>        a local model/gpt.py checkpoint folder
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml

from model.checkpoint import load_pretrained
from model.convert_openai import convert
from model.tokenizer import Tokenizer, gpt2_tokenizer

logger = logging.getLogger(__name__)

DEFAULT_REGISTRY = Path(__file__).resolve().parent.parent / "models.yaml"
_ENV_VAR = re.compile(r"\$\{([A-Z0-9_]+)\}")
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
DEFAULT_STEER_SCALE = 2.0


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    source: str
    dtype: str = "float32"
    # Layer pills offered on the Steering tab (1-indexed) and the default one; derived
    # from the model's depth when not given.
    steer_layers: tuple[int, ...] | None = None
    steer_default: int | None = None
    # Strength ±8 adds up to steer_scale × (mean(toward) − mean(away)).
    steer_scale: float = DEFAULT_STEER_SCALE


@dataclass
class LoadedModel:
    spec: ModelSpec
    model: nn.Module
    tokenizer: Tokenizer = field(default_factory=gpt2_tokenizer)

    @property
    def n_layer(self) -> int:
        return self.model.config.n_layer

    @property
    def n_head(self) -> int:
        return self.model.config.n_head

    def steering_layers(self) -> tuple[list[int], int]:
        return steering_layers(self.n_layer, self.spec.steer_layers, self.spec.steer_default)


def steering_layers(n_layer: int, layers: tuple[int, ...] | None = None, default: int | None = None) -> tuple[list[int], int]:
    """Five pills centred on the middle layer, spaced by ~n_layer/12 (GPT-2 small: 4–8, default 6)."""
    if layers:
        chosen = sorted(layers)
        return chosen, default if default in chosen else chosen[len(chosen) // 2]
    centre = default or n_layer // 2
    step = max(1, round(n_layer / 12))
    chosen = [centre + k * step for k in range(-2, 3) if 1 <= centre + k * step <= n_layer]
    return chosen, centre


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


def _spec(entry: dict[str, Any]) -> ModelSpec:
    dtype = str(entry.get("dtype", "float32"))
    if dtype not in DTYPES:
        raise ValueError(f"model {entry.get('id')}: dtype must be one of {sorted(DTYPES)}")
    layers = entry.get("steer_layers")
    return ModelSpec(
        id=str(entry["id"]),
        label=str(entry["label"]),
        source=str(entry["source"]),
        dtype=dtype,
        steer_layers=tuple(int(x) for x in layers) if layers else None,
        steer_default=int(entry["steer_default"]) if entry.get("steer_default") is not None else None,
        steer_scale=float(entry.get("steer_scale", DEFAULT_STEER_SCALE)),
    )


def read_specs(path: str | os.PathLike = DEFAULT_REGISTRY) -> list[ModelSpec]:
    entries = yaml.safe_load(Path(path).read_text()) or []
    specs = [_spec(e) for e in entries]
    ids = [s.id for s in specs]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate model ids in {path}: {ids}")
    return specs


def load_source(
    source: str, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32
) -> tuple[nn.Module, Tokenizer]:
    """Resolve one `source` string to (model, tokenizer)."""
    if source == "openai":
        return load_pretrained(convert(), device=device, dtype=dtype), gpt2_tokenizer()
    if source.startswith("qwen3:"):
        from model.qwen3_loader import load_qwen3

        return load_qwen3(expand_env(source[len("qwen3:") :]), device=device, dtype=dtype)
    return load_pretrained(expand_env(source), device=device, dtype=dtype), gpt2_tokenizer()


def load_models(
    path: str | os.PathLike = DEFAULT_REGISTRY, device: str | torch.device = "cpu"
) -> dict[str, LoadedModel]:
    """Load every model in the registry whose weights resolve; skip the rest with a log line."""
    specs = read_specs(path)
    loaded: dict[str, LoadedModel] = {}
    for spec in specs:
        try:
            model, tokenizer = load_source(spec.source, device, DTYPES[spec.dtype])
            loaded[spec.id] = LoadedModel(spec=spec, model=model, tokenizer=tokenizer)
            logger.info(f"loaded model {spec.id} from {spec.source} ({spec.dtype})")
        except Exception as exc:  # noqa: BLE001 - any failure means "not available yet"
            logger.warning(f"skipping model {spec.id} ({spec.source}): {type(exc).__name__}: {exc}")
    logger.info(f"loaded {len(loaded)} of {len(specs)} models: {list(loaded)}")
    return loaded
