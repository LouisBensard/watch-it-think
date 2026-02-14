from __future__ import annotations

import torch

from interp.logit_lens import first_top1_layer, lens_distributions, logit_lens

PROMPT = "The capital of France is"


class TestLogitLens:
    def test_last_layer_equals_model_output(self, openai_model, gpt2_tok):
        """The layer-12 lens is the model's output distribution.

        Equal up to float32 rounding (~2e-6): the lens unembeds one position while the
        forward pass unembeds the whole sequence, and BLAS rounds the two shapes differently.
        """
        ids = gpt2_tok.encode(PROMPT)
        with torch.no_grad():
            logits, _ = openai_model(torch.tensor([gpt2_tok.with_bos(ids)]))
        expected = torch.softmax(logits[0, -1].float(), dim=-1)
        lens = lens_distributions(openai_model, gpt2_tok, ids, len(ids) - 1)
        torch.testing.assert_close(lens[-1], expected, atol=1e-5, rtol=0)

    def test_twelve_layers_of_top_five(self, openai_model, gpt2_tok):
        """One row per layer (1..12), each with 5 tokens in descending probability."""
        ids = gpt2_tok.encode(PROMPT)
        result = logit_lens(openai_model, gpt2_tok, ids, len(ids) - 1)
        assert [layer.layer for layer in result.layers] == list(range(1, 13))
        for layer in result.layers:
            probs = [t.prob for t in layer.top]
            assert len(probs) == 5 and probs == sorted(probs, reverse=True)

    def test_target_is_next_token_when_there_is_one(self, openai_model, gpt2_tok):
        """Before the last position, the target is the actual next token."""
        ids = gpt2_tok.encode(PROMPT)
        result = logit_lens(openai_model, gpt2_tok, ids, 1)
        assert result.target_id == ids[2]
        assert result.target == " of"

    def test_target_is_final_top1_at_last_position(self, openai_model, gpt2_tok):
        """At the last position, the target is layer 12's top-1 guess."""
        ids = gpt2_tok.encode(PROMPT)
        result = logit_lens(openai_model, gpt2_tok, ids, len(ids) - 1)
        assert result.target_id == result.layers[-1].top[0].id
        assert result.target_prob_by_layer[-1] == result.layers[-1].top[0].prob

    def test_target_prob_by_layer_matches_distributions(self, openai_model, gpt2_tok):
        """target_prob_by_layer[L-1] is the target's lens probability at layer L."""
        ids = gpt2_tok.encode(PROMPT)
        result = logit_lens(openai_model, gpt2_tok, ids, 2)
        probs = lens_distributions(openai_model, gpt2_tok, ids, 2)
        assert result.target_prob_by_layer == [float(p) for p in probs[:, result.target_id]]


class TestFirstTop1Layer:
    def test_finds_first_layer_with_answer_on_top(self, openai_model, gpt2_tok):
        """first_top1_layer returns the first layer whose top-1 is the answer, or None."""
        ids = gpt2_tok.encode(PROMPT)
        probs = lens_distributions(openai_model, gpt2_tok, ids, len(ids) - 1)
        top1 = probs.argmax(dim=-1).tolist()
        answer = top1[-1]
        assert first_top1_layer(openai_model, gpt2_tok, ids, answer) == top1.index(answer) + 1
        never = next(t for t in range(50257) if t not in top1)
        assert first_top1_layer(openai_model, gpt2_tok, ids, never) is None


class TestResidualReuse:
    def test_stack_of_longer_sequence_gives_same_lens(self, openai_model, gpt2_tok):
        """Attention is causal: the lens from a longer sequence's residuals equals the prefix's."""
        from interp.logit_lens import residual_stack

        ids = gpt2_tok.encode("The capital of France is Paris, a city of light")
        short = lens_distributions(openai_model, gpt2_tok, ids, 3)
        reused = lens_distributions(openai_model, gpt2_tok, ids, 3, resid=residual_stack(openai_model, gpt2_tok, ids))
        torch.testing.assert_close(reused, short, atol=1e-5, rtol=0)

    def test_follow_model_targets_the_top_guess(self, openai_model, gpt2_tok):
        """With follow_model, the target is the final top-1 even when a next token exists."""
        ids = gpt2_tok.encode(PROMPT)
        result = logit_lens(openai_model, gpt2_tok, ids, 1, follow_model=True)
        assert result.target_id == result.layers[-1].top[0].id
