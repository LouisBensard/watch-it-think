from __future__ import annotations

import pytest

from model.tokenizer import GPT2Tokenizer, HFTokenizer


@pytest.fixture(scope="module")
def qwen_tok() -> HFTokenizer:
    from model.qwen3_loader import resolve

    return HFTokenizer(resolve("Qwen/Qwen3-0.6B-Base") / "tokenizer.json")


TEXTS = ["The capital of France is", "naïve café — 東京", "def f(x):\n    return x"]


class TestQwenTokenizer:
    @pytest.mark.parametrize("text", TEXTS)
    def test_round_trip(self, qwen_tok, text):
        """decode(encode(text)) == text."""
        assert qwen_tok.decode(qwen_tok.encode(text)) == text

    def test_bos_is_endoftext(self, qwen_tok):
        """The sequence-start token is <|endoftext|> (151643) and is not added by encode()."""
        assert qwen_tok.bos_id == 151643
        assert qwen_tok.bos_id not in qwen_tok.encode("Hello")

    def test_token_text_keeps_leading_space(self, qwen_tok):
        """Single-token display text keeps the leading space ("·Paris" in the UI)."""
        assert [qwen_tok.token_text(t) for t in qwen_tok.encode("Hello Paris")] == ["Hello", " Paris"]


class TestGPT2Tokenizer:
    @pytest.mark.parametrize("text", TEXTS)
    def test_round_trip(self, text):
        """decode(encode(text)) == text."""
        tok = GPT2Tokenizer()
        assert tok.decode(tok.encode(text)) == text

    def test_bos_and_vocab(self):
        """BOS is <|endoftext|> (50256) and the vocabulary has 50257 tokens."""
        tok = GPT2Tokenizer()
        assert (tok.bos_id, tok.vocab_size) == (50256, 50257)
