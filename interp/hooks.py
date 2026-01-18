"""Forward hooks: record the residual stream and attention, or add a steering vector.

    with trace(model, attention=True) as t:
        model(ids)
    t.residual(12)      # (B, T, d_model), the residual stream after block 12
    t.attention(5)      # (B, n_head, T, T), attention probabilities in block 5 (0-indexed)

Layer numbering: `residual(L)` is 1-indexed (L = 1..n_layer, the output of block L), as
in the logit lens and steering. `attention(i)` takes the 0-indexed block, matching head
names such as "5.1".
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from model.gpt import GPT

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Steer:
    """Add `vector` (d_model,) to the residual stream after block `layer` (1-indexed), at every position."""

    layer: int
    vector: torch.Tensor


@dataclass
class Trace:
    residuals: list[torch.Tensor | None] = field(default_factory=list)
    attentions: list[torch.Tensor | None] = field(default_factory=list)

    def residual(self, layer: int) -> torch.Tensor:
        if not 1 <= layer <= len(self.residuals):
            raise IndexError(f"layer must be 1..{len(self.residuals)}, got {layer}")
        value = self.residuals[layer - 1]
        if value is None:
            raise RuntimeError("no forward pass recorded")
        return value

    def attention(self, block: int) -> torch.Tensor:
        if not self.attentions:
            raise RuntimeError("attention was not captured; use trace(model, attention=True)")
        value = self.attentions[block]
        if value is None:
            raise RuntimeError("no forward pass recorded")
        return value


@contextmanager
def trace(
    model: GPT,
    residuals: bool = True,
    attention: bool = False,
    steer: Steer | None = None,
) -> Iterator[Trace]:
    """Record per forward pass (the latest pass overwrites the previous one)."""
    n_layer = model.config.n_layer
    if steer is not None:
        if not 1 <= steer.layer <= n_layer:
            raise ValueError(f"steer.layer must be 1..{n_layer}, got {steer.layer}")
        if steer.vector.shape != (model.config.n_embd,):
            raise ValueError(f"steer.vector must have shape ({model.config.n_embd},)")

    result = Trace(
        residuals=[None] * n_layer if residuals else [],
        attentions=[None] * n_layer if attention else [],
    )
    handles: list[torch.utils.hooks.RemovableHandle] = []
    previous_capture = [block.attn.capture for block in model.blocks]

    def block_hook(index: int):
        def hook(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> torch.Tensor | None:
            if steer is not None and index == steer.layer - 1:
                output = output + steer.vector.to(dtype=output.dtype, device=output.device)
            if residuals:
                result.residuals[index] = output.detach()
            return output if steer is not None and index == steer.layer - 1 else None

        return hook

    def attention_hook(index: int):
        def hook(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
            result.attentions[index] = output.detach()

        return hook

    try:
        for i, block in enumerate(model.blocks):
            if residuals or (steer is not None and i == steer.layer - 1):
                handles.append(block.register_forward_hook(block_hook(i)))
            if attention:
                block.attn.capture = True
                handles.append(block.attn.probs.register_forward_hook(attention_hook(i)))
        yield result
    finally:
        for handle in handles:
            handle.remove()
        for block, capture in zip(model.blocks, previous_capture):
            block.attn.capture = capture
