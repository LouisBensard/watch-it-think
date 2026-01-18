from __future__ import annotations

import pytest
import torch

from interp.attention import attention_from, attention_pattern
from interp.text import BOS_TEXT, encode

PROMPT = "The capital of France is"


@pytest.fixture(scope="module")
def pattern(openai_model):
    return attention_pattern(openai_model, encode(PROMPT))


class TestAttentionPattern:
    def test_rows_sum_to_one(self, pattern):
        """Every head's attention row is a probability distribution."""
        torch.testing.assert_close(pattern.sum(dim=-1), torch.ones(pattern.shape[:-1]), atol=1e-5, rtol=0)

    def test_future_positions_get_zero_weight(self, pattern):
        """Nothing above the diagonal: no position attends to a later one."""
        future = torch.ones(pattern.shape[-2:], dtype=torch.bool).triu(diagonal=1)
        assert (pattern[..., future] == 0).all()


class TestAttentionFrom:
    def test_returns_bos_and_tokens_up_to_position(self, openai_model):
        """From position p: ⟨bos⟩ plus tokens 0..p, with weights summing to 1."""
        ids = encode(PROMPT)
        row = attention_from(openai_model, ids, 2, layer=5, head=1)
        assert [t.text for t in row] == [BOS_TEXT, "The", " capital", " of"]
        assert sum(t.weight for t in row) == pytest.approx(1.0, abs=1e-5)

    def test_matches_full_pattern(self, openai_model, pattern):
        """The single-head row equals the corresponding row of the full pattern."""
        ids = encode(PROMPT)
        row = attention_from(openai_model, ids, len(ids) - 1, layer=7, head=2)
        expected = pattern[7, 2, len(ids)].tolist()
        assert [t.weight for t in row] == pytest.approx(expected, abs=1e-6)

    def test_rejects_bad_head(self, openai_model):
        """Layer and head are 0-indexed and bounded."""
        with pytest.raises(IndexError):
            attention_from(openai_model, encode(PROMPT), 0, layer=12, head=0)
