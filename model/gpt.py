"""GPT-2 (124M) with learned or rotary position embeddings.

This is the only model definition in the repo: training, evals and the app all use it.
Parameter names follow nanoGPT (`transformer.wte`, `transformer.h.{i}.attn.c_attn`, ...).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

GPT2_VOCAB_SIZE = 50257
EOT_TOKEN_ID = 50256  # <|endoftext|>, also used as the beginning-of-sequence token

PosEncoding = Literal["learned", "rope"]


@dataclass
class GPTConfig:
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    vocab_size: int = GPT2_VOCAB_SIZE  # the real vocabulary
    block_size: int = 1024
    pos_encoding: PosEncoding = "learned"
    rope_theta: float = 10000.0
    # Training only: embedding rows are padded to this size for faster matmuls.
    # Logits beyond `vocab_size` are masked to -inf. Exported checkpoints are unpadded.
    padded_vocab_size: int | None = field(default=None)

    def __post_init__(self) -> None:
        if self.pos_encoding not in ("learned", "rope"):
            raise ValueError(f"pos_encoding must be 'learned' or 'rope', got {self.pos_encoding!r}")
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")
        if self.pos_encoding == "rope" and (self.n_embd // self.n_head) % 2 != 0:
            raise ValueError("RoPE needs an even head dimension")
        if self.padded_vocab_size is not None and self.padded_vocab_size < self.vocab_size:
            raise ValueError("padded_vocab_size must be >= vocab_size")

    @property
    def embedding_rows(self) -> int:
        return self.padded_vocab_size or self.vocab_size

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def to_json_dict(self) -> dict:
        """The fields written to `config.json` (the unpadded, exported format)."""
        d = asdict(self)
        d.pop("padded_vocab_size")
        return d


def rope_tables(head_dim: int, block_size: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin tables of shape (block_size, head_dim), rotate-half layout."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(block_size, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (T, head_dim / 2)
    emb = torch.cat((freqs, freqs), dim=-1)  # (T, head_dim)
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate x of shape (B, n_head, T, head_dim) by position. cos/sin: (T, head_dim)."""
    return x * cos + _rotate_half(x) * sin


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.c_proj.RESIDUAL_SCALE_INIT = True
        # When True, attention is computed explicitly and the probabilities pass through
        # `self.probs`, an identity module that `interp/hooks.py` attaches a forward hook to.
        self.capture = False
        self.probs = nn.Identity()

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        if rope is not None:
            cos, sin = rope
            cos = cos[:T].to(q.dtype)
            sin = sin[:T].to(q.dtype)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        if self.capture:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            scores = scores.masked_fill(~causal, float("-inf"))
            att = self.probs(F.softmax(scores, dim=-1))  # (B, n_head, T, T)
            y = att @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.c_proj.RESIDUAL_SCALE_INIT = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(self.gelu(self.c_fc(x)))


class Block(nn.Module):
    """Pre-LayerNorm transformer block. Its output is the residual stream after the block."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), rope)
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.config = cfg
        modules: dict[str, nn.Module] = {"wte": nn.Embedding(cfg.embedding_rows, cfg.n_embd)}
        if cfg.pos_encoding == "learned":
            modules["wpe"] = nn.Embedding(cfg.block_size, cfg.n_embd)
        modules["h"] = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        modules["ln_f"] = nn.LayerNorm(cfg.n_embd)
        self.transformer = nn.ModuleDict(modules)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.embedding_rows, bias=False)
        self.transformer.wte.weight = self.lm_head.weight  # weight tying

        if cfg.pos_encoding == "rope":
            cos, sin = rope_tables(cfg.head_dim, cfg.block_size, cfg.rope_theta)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        if cfg.embedding_rows > cfg.vocab_size:
            pad_mask = torch.zeros(cfg.embedding_rows, dtype=torch.bool)
            pad_mask[cfg.vocab_size :] = True
            self.register_buffer("vocab_pad_mask", pad_mask, persistent=False)
        else:
            self.vocab_pad_mask = None

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            std = 0.02
            if getattr(module, "RESIDUAL_SCALE_INIT", False):
                std *= (2 * self.config.n_layer) ** -0.5
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @property
    def blocks(self) -> nn.ModuleList:
        return self.transformer.h

    def num_params(self) -> int:
        """Parameter count, with the tied embedding counted once."""
        return sum(p.numel() for p in self.parameters())

    def set_attention_capture(self, on: bool) -> None:
        for block in self.blocks:
            block.attn.capture = on

    def unembed(self, h: torch.Tensor) -> torch.Tensor:
        """Final LayerNorm, then the tied unembedding. Padded vocabulary rows get -inf."""
        logits = self.lm_head(self.transformer.ln_f(h))
        if self.vocab_pad_mask is not None:
            logits = logits.masked_fill(self.vocab_pad_mask, float("-inf"))
        return logits

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        if T > self.config.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.config.block_size}")
        x = self.transformer.wte(idx)
        rope = None
        if self.config.pos_encoding == "learned":
            pos = torch.arange(T, dtype=torch.long, device=idx.device)
            x = x + self.transformer.wpe(pos)
        else:
            rope = (self.rope_cos, self.rope_sin)
        for block in self.blocks:
            x = block(x, rope)
        logits = self.unembed(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.7,
        top_k: int | None = 50,
        generator: torch.Generator | None = None,
        greedy_first: bool = False,
    ) -> Iterator[int]:
        """Sample tokens one at a time from a (1, T) prompt; yields each new token id.

        No KV cache: every step re-runs the full sequence, so forward hooks (for example
        steering) see and modify every position on every step. With `greedy_first`, the
        first new token is the model's top-1 guess and sampling starts after it.
        """
        if idx.dim() != 2 or idx.size(0) != 1:
            raise ValueError("generate expects a single sequence of shape (1, T)")
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        for step in range(max_new_tokens):
            context = idx[:, -self.config.block_size :]
            logits, _ = self(context)
            logits = logits[0, -1, : self.config.vocab_size].float()
            if greedy_first and step == 0:
                next_id = logits.argmax().view(1)
            else:
                next_id = sample(logits, temperature, top_k, generator)
            idx = torch.cat((idx, next_id.view(1, 1).to(idx.device)), dim=1)
            yield int(next_id.item())


def sample(
    logits: torch.Tensor, temperature: float, top_k: int | None, generator: torch.Generator | None
) -> torch.Tensor:
    """Temperature, then top-k sampling from a 1-D logits vector; returns a 1-element tensor."""
    logits = logits / temperature
    if top_k is not None:
        k = min(top_k, logits.size(-1))
        kth = torch.topk(logits, k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)
