from __future__ import annotations

import pytest
import torch

from model.checkpoint import load_pretrained

PROMPTS = [
    "The capital of France is",
    "Once upon a time, in a small village by the sea,",
    "def fibonacci(n):\n    return",
]


@pytest.fixture(scope="module")
def openai_model_f64(openai_dir):
    return load_pretrained(openai_dir, dtype=torch.float64)


@pytest.fixture(scope="module")
def hf_gpt2_f64(hf_gpt2):
    import copy

    return copy.deepcopy(hf_gpt2).double()


class TestOpenAIConversion:
    @pytest.mark.parametrize("prompt", PROMPTS)
    def test_logits_match_transformers(self, openai_model_f64, hf_gpt2_f64, tokenizer, prompt):
        """Converted weights reproduce transformers' GPT-2 logits (atol 1e-4).

        Compared in float64: in float32 the two implementations accumulate matmuls in a
        different order, which alone moves logits of magnitude ~100 by up to ~1.5e-4.
        """
        ids = torch.tensor([tokenizer.encode(prompt)])
        with torch.no_grad():
            ours, _ = openai_model_f64(ids)
            theirs = hf_gpt2_f64(ids).logits
        torch.testing.assert_close(ours, theirs, atol=1e-4, rtol=0)

    @pytest.mark.parametrize("prompt", PROMPTS)
    def test_float32_logits_match_transformers(self, openai_model, hf_gpt2, tokenizer, prompt):
        """In float32 (the app's dtype) logits agree to within accumulation noise (atol 1e-3)."""
        ids = torch.tensor([tokenizer.encode(prompt)])
        with torch.no_grad():
            ours, _ = openai_model(ids)
            theirs = hf_gpt2(ids).logits
        torch.testing.assert_close(ours, theirs, atol=1e-3, rtol=0)

    def test_converted_config(self, openai_model):
        """The converted model is GPT-2 small with learned positions and an unpadded vocab."""
        cfg = openai_model.config
        assert (cfg.n_layer, cfg.n_head, cfg.n_embd, cfg.block_size) == (12, 12, 768, 1024)
        assert cfg.vocab_size == 50257 and cfg.padded_vocab_size is None
        assert cfg.pos_encoding == "learned"
