"""Shared fixtures. Tests run on CPU; OpenAI weights are downloaded once and cached in .cache/."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import tiktoken
import torch

from model.checkpoint import load_pretrained
from model.convert_openai import convert
from model.gpt import GPT, GPTConfig, PosEncoding
from model.tokenizer import GPT2Tokenizer, gpt2_tokenizer

TINY_PADDED_VOCAB = 50304


@pytest.fixture(scope="session")
def tokenizer() -> tiktoken.Encoding:
    return tiktoken.get_encoding("gpt2")


@pytest.fixture(scope="session")
def gpt2_tok() -> GPT2Tokenizer:
    return gpt2_tokenizer()


@pytest.fixture(scope="session")
def openai_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Converted fresh each session (the raw download is cached by huggingface_hub),
    so the conversion tests exercise convert_state_dict, not an old cached copy."""
    return convert(tmp_path_factory.mktemp("openai-gpt2"), force=True)


@pytest.fixture(scope="session")
def openai_model(openai_dir: Path) -> GPT:
    return load_pretrained(openai_dir)


@pytest.fixture(scope="session")
def hf_gpt2():
    transformers = pytest.importorskip("transformers")  # test-only dependency
    model = transformers.GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="eager")
    return model.eval()


@pytest.fixture
def tiny_config() -> Callable[..., GPTConfig]:
    """Factory for the 2-layer, d_model 64 test model."""

    def make(pos_encoding: PosEncoding = "learned", padded: bool = True, block_size: int = 32) -> GPTConfig:
        return GPTConfig(
            n_layer=2,
            n_head=4,
            n_embd=64,
            block_size=block_size,
            pos_encoding=pos_encoding,
            padded_vocab_size=TINY_PADDED_VOCAB if padded else None,
        )

    return make


@pytest.fixture
def tiny_model(tiny_config: Callable[..., GPTConfig]) -> Callable[..., GPT]:
    """Factory for a seeded tiny model."""

    def make(pos_encoding: PosEncoding = "learned", padded: bool = True, seed: int = 0, block_size: int = 32) -> GPT:
        torch.manual_seed(seed)
        return GPT(tiny_config(pos_encoding, padded, block_size))

    return make


@pytest.fixture
def token_batch() -> torch.Tensor:
    """A fixed (4, 33) batch of token ids; inputs are [:, :-1], targets [:, 1:]."""
    g = torch.Generator().manual_seed(1234)
    return torch.randint(0, 50257, (4, 33), generator=g)


@pytest.fixture(scope="session")
def qwen_small():
    """The real Qwen3-0.6B-Base in float32 and its tokenizer (downloaded once by huggingface_hub)."""
    from model.qwen3_loader import load_qwen3

    return load_qwen3("Qwen/Qwen3-0.6B-Base", dtype=torch.float32)
