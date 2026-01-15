"""Convert OpenAI's GPT-2 (124M) weights from the Hugging Face Hub to this repo's format.

Usage: python -m model.convert_openai [--out DIR]
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from model.checkpoint import CONFIG_FILE, WEIGHTS_FILE, save_pretrained
from model.gpt import GPT, GPTConfig

logger = logging.getLogger(__name__)

HF_REPO = "openai-community/gpt2"
# Hugging Face stores these as Conv1D weights of shape (in, out); nn.Linear wants (out, in).
CONV1D_SUFFIXES = (".attn.c_attn.weight", ".attn.c_proj.weight", ".mlp.c_fc.weight", ".mlp.c_proj.weight")
# Non-parameter buffers in older HF checkpoints (the causal mask). The leading dot keeps
# these from matching real parameters such as `h.0.attn.c_attn.bias`.
SKIP_SUFFIXES = (".attn.bias", ".attn.masked_bias")


def cache_root() -> Path:
    return Path(os.environ.get("WIT_CACHE", Path(__file__).resolve().parent.parent / ".cache"))


def default_out_dir() -> Path:
    return cache_root() / "models" / "openai-gpt2"


def convert_state_dict(hf: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Map Hugging Face GPT-2 tensor names to nanoGPT names, transposing Conv1D weights."""
    out: dict[str, torch.Tensor] = {}
    for key, value in hf.items():
        name = key.removeprefix("transformer.")
        if name.endswith(SKIP_SUFFIXES) or name == "lm_head.weight":
            continue
        if name.endswith(CONV1D_SUFFIXES):
            value = value.t()
        out[f"transformer.{name}"] = value.contiguous()
    return out


def convert(out_dir: str | os.PathLike | None = None, force: bool = False) -> Path:
    """Download, convert and cache OpenAI's GPT-2. Returns the exported folder."""
    out = Path(out_dir) if out_dir is not None else default_out_dir()
    if not force and (out / CONFIG_FILE).exists() and (out / WEIGHTS_FILE).exists():
        logger.info(f"using cached OpenAI GPT-2 at {out}")
        return out

    logger.info(f"downloading {HF_REPO} weights")
    hf_path = hf_hub_download(repo_id=HF_REPO, filename=WEIGHTS_FILE)
    tensors = convert_state_dict(load_file(hf_path))

    model = GPT(GPTConfig(pos_encoding="learned"))
    missing, unexpected = model.load_state_dict(tensors, strict=False)
    if unexpected or set(missing) - {"lm_head.weight"}:
        raise KeyError(f"conversion mismatch: missing={missing} unexpected={unexpected}")
    save_pretrained(model, out)
    logger.info(f"converted OpenAI GPT-2 to {out}")
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(convert(args.out, force=args.force))


if __name__ == "__main__":
    main()
