"""Qwen3 dense decoder (0.6B / 1.7B base models), written from scratch.

Same interface as model/gpt.py so the hooks and every interpretability method work on
both: `blocks` (each block outputs the residual stream after it), `unembed(h)`,
`set_attention_capture(on)`, a per-attention `probs` identity module for hooks, and a
streaming `generate()`. Parameter names match the Hugging Face checkpoints
(`model.layers.{i}.self_attn.q_proj`, ...), so weights load without renaming.

Architecture: pre-RMSNorm blocks; grouped-query attention with an RMSNorm on each
query and key head (QK-norm) before rotary embeddings; SwiGLU MLP; final RMSNorm;
output layer tied to the token embedding.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.gpt import apply_rope, sample

logger = logging.getLogger(__name__)

KVCache = list[tuple[torch.Tensor, torch.Tensor]]


@dataclass
class Qwen3Config:
    vocab_size: int = 151936
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    tie_word_embeddings: bool = True
    # The app never needs Qwen3's full 32k context; this sizes the rotary tables.
    block_size: int = 4096

    def __post_init__(self) -> None:
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be a multiple of num_key_value_heads")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for rotary embeddings")

    # The names the interpretability code uses for every model.
    @property
    def n_layer(self) -> int:
        return self.num_hidden_layers

    @property
    def n_head(self) -> int:
        return self.num_attention_heads

    @property
    def n_embd(self) -> int:
        return self.hidden_size

    @classmethod
    def from_hf(cls, d: dict[str, Any], block_size: int = 4096) -> Qwen3Config:
        if d.get("model_type") != "qwen3":
            raise ValueError(f"not a Qwen3 config: model_type={d.get('model_type')!r}")
        if d.get("attention_bias"):
            raise ValueError("attention biases are not supported")
        if d.get("rope_scaling") or d.get("use_sliding_window"):
            raise ValueError("rope scaling and sliding-window attention are not supported")
        return cls(
            vocab_size=d["vocab_size"],
            hidden_size=d["hidden_size"],
            intermediate_size=d["intermediate_size"],
            num_hidden_layers=d["num_hidden_layers"],
            num_attention_heads=d["num_attention_heads"],
            num_key_value_heads=d["num_key_value_heads"],
            head_dim=d.get("head_dim") or d["hidden_size"] // d["num_attention_heads"],
            rms_norm_eps=d["rms_norm_eps"],
            rope_theta=float(d["rope_theta"]),
            tie_word_embeddings=d.get("tie_word_embeddings", True),
            block_size=block_size,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RMSNorm(nn.Module):
    """x / sqrt(mean(x²) + eps) · weight, computed in float32 like the reference."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x32.to(dtype)


def rope_tables(head_dim: int, length: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim))
    freqs = torch.outer(torch.arange(length, dtype=torch.float32), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


class Attention(nn.Module):
    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.n_head = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_head * self.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        # Same capture mechanism as model/gpt.py: explicit softmax through `probs`.
        self.capture = False
        self.probs = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, T, self.n_head, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(B, T, self.n_kv, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos.to(q.dtype), sin.to(q.dtype))
        k = apply_rope(k, cos.to(k.dtype), sin.to(k.dtype))
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        present = (k, v)

        groups = self.n_head // self.n_kv
        k_all = k.repeat_interleave(groups, dim=1)
        v_all = v.repeat_interleave(groups, dim=1)
        S = k_all.size(2)  # keys = past + current
        if self.capture:
            if past is not None:
                raise RuntimeError("attention capture is not supported with a KV cache")
            scores = (q @ k_all.transpose(-2, -1)) / math.sqrt(self.head_dim)
            causal = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)
            scores = scores.masked_fill(~causal, float("-inf"))
            # Softmax in float32 for half-precision models, in the model's own dtype otherwise.
            low = scores.dtype in (torch.bfloat16, torch.float16)
            att = self.probs(F.softmax(scores.float() if low else scores, dim=-1).to(q.dtype))
            y = att @ v_all
        elif T == 1:
            y = F.scaled_dot_product_attention(q, k_all, v_all)  # one new query sees every key
        else:
            causal = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)
            y = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=causal)
        y = y.transpose(1, 2).reshape(B, T, self.n_head * self.head_dim)
        return self.o_proj(y), present


class MLP(nn.Module):
    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    """Its output is the residual stream after the block (what hooks record and steer)."""

    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)
        self._present: tuple[torch.Tensor, torch.Tensor] | None = None

    @property
    def attn(self) -> Attention:  # the name interp/hooks.py uses
        return self.self_attn

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        a, self._present = self.self_attn(self.input_layernorm(x), cos, sin, past)
        x = x + a
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3Inner(nn.Module):
    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([Block(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class Qwen3(nn.Module):
    def __init__(self, cfg: Qwen3Config) -> None:
        super().__init__()
        self.config = cfg
        self.model = Qwen3Inner(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        cos, sin = rope_tables(cfg.head_dim, cfg.block_size, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.vocab_pad_mask = None

    @property
    def blocks(self) -> nn.ModuleList:
        return self.model.layers

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def set_attention_capture(self, on: bool) -> None:
        for block in self.blocks:
            block.attn.capture = on

    def unembed(self, h: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.model.norm(h))

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        cache: KVCache | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Logits for `idx`. With `cache` (a list, filled in place), positions continue after it."""
        B, T = idx.shape
        start = cache[0][0].size(2) if cache else 0
        if start + T > self.config.block_size:
            raise ValueError(f"sequence length {start + T} exceeds block_size {self.config.block_size}")
        cos = self.rope_cos[start : start + T]
        sin = self.rope_sin[start : start + T]
        x = self.model.embed_tokens(idx)
        new_cache: KVCache = []
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, cache[i] if cache else None)
            new_cache.append(block._present)  # type: ignore[arg-type]
            block._present = None
        if cache is not None:
            cache[:] = new_cache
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
        """Sample from a (1, T) prompt with a KV cache, yielding each new token id.

        Hooks still see every position: the prompt in the first pass, then one new
        position per step, and cached keys/values carry the earlier (hooked) residuals.
        """
        if idx.dim() != 2 or idx.size(0) != 1:
            raise ValueError("generate expects a single sequence of shape (1, T)")
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        cache: KVCache = []
        logits, _ = self(idx, cache=cache)
        for step in range(max_new_tokens):
            next_logits = logits[0, -1].float()
            if greedy_first and step == 0:
                next_id = next_logits.argmax().view(1)
            else:
                next_id = sample(next_logits, temperature, top_k, generator)
            yield int(next_id.item())
            if step + 1 < max_new_tokens:
                logits, _ = self(next_id.view(1, 1).to(idx.device), cache=cache)

