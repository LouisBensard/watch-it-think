"""Load Qwen3 base checkpoints from the Hugging Face Hub (or a local folder) into model/qwen3.py."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import torch
from safetensors.torch import load_file

from model.qwen3 import Qwen3, Qwen3Config, rope_tables
from model.tokenizer import HFTokenizer

logger = logging.getLogger(__name__)

FILES = ["config.json", "tokenizer.json", "*.safetensors", "model.safetensors.index.json"]


def resolve(source: str | os.PathLike) -> Path:
    local = Path(source)
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=str(source), allow_patterns=FILES))


def load_qwen3(
    source: str | os.PathLike,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[Qwen3, HFTokenizer]:
    """Model and tokenizer from a Hub repo id (e.g. Qwen/Qwen3-1.7B-Base) or a local folder."""
    path = resolve(source)
    cfg = Qwen3Config.from_hf(json.loads((path / "config.json").read_text()))
    with torch.device("meta"):
        model = Qwen3(cfg)
    tensors: dict[str, torch.Tensor] = {}
    for shard in sorted(path.glob("*.safetensors")):
        tensors.update(load_file(str(shard), device=str(device)))
    if not tensors:
        raise FileNotFoundError(f"no .safetensors files in {path}")
    # Convert once (a no-op for bf16 checkpoints served in bf16) and let the meta-device
    # model adopt these tensors directly, instead of allocating and copying a second set.
    tensors = {k: v.to(dtype) for k, v in tensors.items()}
    missing, unexpected = model.load_state_dict(tensors, strict=False, assign=True)
    allowed_missing = {"lm_head.weight"} if cfg.tie_word_embeddings else set()
    if unexpected or set(missing) - allowed_missing:
        raise KeyError(f"checkpoint mismatch: missing={sorted(set(missing) - allowed_missing)} unexpected={unexpected}")
    if cfg.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight
    # The rotary tables are non-persistent buffers still on the meta device; build them in float32.
    cos, sin = rope_tables(cfg.head_dim, cfg.block_size, cfg.rope_theta)
    model.rope_cos = cos.to(device)
    model.rope_sin = sin.to(device)
    model.eval()
    tokenizer = HFTokenizer(path / "tokenizer.json")
    logger.info(f"loaded Qwen3 ({model.num_params():,} params, {dtype}) from {path}")
    return model, tokenizer
