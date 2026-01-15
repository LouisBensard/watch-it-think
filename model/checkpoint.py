"""Checkpoint formats.

Exported format (what the app loads, and what goes to the Hugging Face Hub): a folder
or Hub repo with `config.json` and `model.safetensors`. The vocabulary is unpadded
(50257 rows) and the tied output layer is stored once, as `transformer.wte.weight`.

Training format (what `train/train.py` writes to the `wit-ckpt` volume): one `.pt`
file with the padded model state, optimizer state, step, and data position.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import fields
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from model.gpt import GPT, GPTConfig

logger = logging.getLogger(__name__)

CONFIG_FILE = "config.json"
WEIGHTS_FILE = "model.safetensors"
TIED_KEY = "lm_head.weight"
EMBED_KEY = "transformer.wte.weight"
_WRAPPER_PREFIXES = ("_orig_mod.", "module.")  # torch.compile and DDP wrappers


def config_from_dict(d: dict[str, Any]) -> GPTConfig:
    known = {f.name for f in fields(GPTConfig)}
    unknown = set(d) - known
    if unknown:
        raise ValueError(f"unknown config fields: {sorted(unknown)}")
    return GPTConfig(**d)


def clean_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip torch.compile / DDP prefixes from parameter names."""
    cleaned: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        changed = True
        while changed:
            changed = False
            for prefix in _WRAPPER_PREFIXES:
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    changed = True
        cleaned[key] = value
    return cleaned


def export_state_dict(state_dict: dict[str, torch.Tensor], vocab_size: int) -> dict[str, torch.Tensor]:
    """State dict in the exported layout: no wrapper prefixes, tied head dropped, vocab unpadded."""
    sd = clean_state_dict(state_dict)
    out: dict[str, torch.Tensor] = {}
    for key, value in sd.items():
        if key == TIED_KEY:
            continue
        if key == EMBED_KEY:
            value = value[:vocab_size]
        out[key] = value.detach().to("cpu", torch.float32).contiguous().clone()
    if EMBED_KEY not in out:
        raise KeyError(f"state dict has no {EMBED_KEY}")
    return out


def save_pretrained(model: GPT, out_dir: str | os.PathLike) -> Path:
    """Write `config.json` and `model.safetensors` (unpadded) to `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = model.config
    tensors = export_state_dict(model.state_dict(), cfg.vocab_size)
    save_file(tensors, str(out / WEIGHTS_FILE), metadata={"format": "pt"})
    (out / CONFIG_FILE).write_text(json.dumps(cfg.to_json_dict(), indent=2) + "\n")
    logger.info(f"saved {len(tensors)} tensors ({cfg.vocab_size} vocab rows) to {out}")
    return out


def _resolve(source: str | os.PathLike) -> Path:
    """A local folder, or a Hub repo id (optionally prefixed with `hf:`) downloaded to the HF cache."""
    text = str(source)
    if text.startswith("hf:"):
        text = text[3:]
    local = Path(text)
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo_id=text, allow_patterns=[CONFIG_FILE, WEIGHTS_FILE])
    return Path(path)


def load_pretrained(
    source: str | os.PathLike,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> GPT:
    """Load an exported checkpoint from a folder or a Hugging Face Hub repo."""
    path = _resolve(source)
    cfg = config_from_dict(json.loads((path / CONFIG_FILE).read_text()))
    if cfg.padded_vocab_size is not None:
        raise ValueError("exported checkpoints must be unpadded")
    model = GPT(cfg)
    tensors = load_file(str(path / WEIGHTS_FILE))
    missing, unexpected = model.load_state_dict(tensors, strict=False)
    if unexpected:
        raise KeyError(f"unexpected keys in {path / WEIGHTS_FILE}: {unexpected}")
    if set(missing) - {TIED_KEY}:
        raise KeyError(f"missing keys in {path / WEIGHTS_FILE}: {sorted(set(missing) - {TIED_KEY})}")
    model.to(device=device, dtype=dtype)
    model.eval()
    logger.info(f"loaded {cfg.pos_encoding} model ({model.num_params():,} params) from {path}")
    return model


def save_training_checkpoint(path: str | os.PathLike, model: GPT, state: dict[str, Any]) -> None:
    """Write a resumable training checkpoint atomically (tmp file, then rename)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {**model.config.to_json_dict(), "padded_vocab_size": model.config.padded_vocab_size},
        "model": clean_state_dict(model.state_dict()),
        **state,
    }
    tmp = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target)


def load_training_checkpoint(path: str | os.PathLike, map_location: str = "cpu") -> dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)


def model_from_training_checkpoint(ckpt: dict[str, Any]) -> GPT:
    """Rebuild the (padded) training model from a checkpoint dict."""
    model = GPT(config_from_dict(ckpt["config"]))
    model.load_state_dict(clean_state_dict(ckpt["model"]))
    return model


def export_training_checkpoint(ckpt_path: str | os.PathLike, out_dir: str | os.PathLike) -> Path:
    """Convert a training checkpoint to the exported (unpadded) format."""
    ckpt = load_training_checkpoint(ckpt_path)
    cfg_dict = dict(ckpt["config"])
    cfg_dict["padded_vocab_size"] = None
    cfg = config_from_dict(cfg_dict)
    model = GPT(cfg)
    tensors = export_state_dict(ckpt["model"], cfg.vocab_size)
    missing, unexpected = model.load_state_dict(tensors, strict=False)
    if unexpected or set(missing) - {TIED_KEY}:
        raise KeyError(f"checkpoint does not match config: missing={missing} unexpected={unexpected}")
    return save_pretrained(model, out_dir)
