"""model/qwen3.py against the transformers reference, plus the KV cache and the real 0.6B."""

from __future__ import annotations

import pytest
import torch

from interp.induction import compute_scores
from interp.logit_lens import lens_distributions
from model.qwen3 import Qwen3, Qwen3Config

TINY = dict(
    vocab_size=1000, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-6, rope_theta=10000.0,
)


@pytest.fixture(scope="module")
def tiny_pair():
    """A random tiny Qwen3 in transformers and the same weights in our implementation, float64."""
    transformers = pytest.importorskip("transformers")  # test-only dependency
    torch.manual_seed(0)
    hf_cfg = transformers.Qwen3Config(**TINY, tie_word_embeddings=True, attention_bias=False, max_position_embeddings=256)
    hf = transformers.Qwen3ForCausalLM(hf_cfg).eval().double()
    for p in hf.parameters():  # norms start at exactly 1; perturb so QK-norm and RMSNorm weights matter
        p.data.add_(torch.randn_like(p) * 0.02)
    ours = Qwen3(Qwen3Config(**TINY, block_size=256)).double().eval()
    missing, unexpected = ours.load_state_dict(hf.state_dict(), strict=False)
    assert not unexpected and set(missing) <= {"lm_head.weight"}
    return hf, ours


@pytest.fixture
def ids() -> torch.Tensor:
    return torch.randint(0, 1000, (2, 17), generator=torch.Generator().manual_seed(5))


class TestMatchesTransformers:
    def test_logits_equal_reference(self, tiny_pair, ids):
        """Same weights, same logits as transformers' Qwen3 (float64, atol 1e-10)."""
        hf, ours = tiny_pair
        with torch.no_grad():
            torch.testing.assert_close(ours(ids)[0], hf(ids).logits, atol=1e-10, rtol=0)

    def test_tied_output_layer(self, tiny_pair):
        """lm_head shares the embedding matrix."""
        _, ours = tiny_pair
        assert ours.lm_head.weight is ours.model.embed_tokens.weight


class TestKVCache:
    def test_incremental_logits_equal_full_forward(self, tiny_pair, ids):
        """Prefill 10 tokens, then feed the rest one at a time: same logits as one full pass."""
        _, ours = tiny_pair
        with torch.no_grad():
            full, _ = ours(ids)
            cache: list = []
            parts = [ours(ids[:, :10], cache=cache)[0]]
            for t in range(10, ids.size(1)):
                parts.append(ours(ids[:, t : t + 1], cache=cache)[0])
        torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=1e-10, rtol=0)

    def test_greedy_generation_matches_uncached_argmax(self, tiny_pair, ids):
        """generate() with the cache picks the same greedy tokens as re-running the full sequence."""
        _, ours = tiny_pair
        prompt = ids[:1, :6]
        cached = list(ours.generate(prompt, 8, top_k=1))
        seq = prompt
        expected = []
        with torch.no_grad():
            for _ in range(8):
                nxt = ours(seq)[0][0, -1].argmax().view(1, 1)
                expected.append(int(nxt))
                seq = torch.cat((seq, nxt), dim=1)
        assert cached == expected


class TestAttentionCapture:
    def test_explicit_attention_matches_sdpa(self, tiny_pair, ids):
        """The explicit softmax path (used by hooks) gives the same logits as SDPA."""
        _, ours = tiny_pair
        with torch.no_grad():
            fast, _ = ours(ids)
            ours.set_attention_capture(True)
            try:
                explicit, _ = ours(ids)
            finally:
                ours.set_attention_capture(False)
        torch.testing.assert_close(explicit, fast, atol=1e-10, rtol=0)


class TestRealQwen3:
    def test_knows_the_capital_of_france(self, qwen_small):
        """Qwen3-0.6B's top-1 after "The capital of France is" is " Paris"."""
        model, tok = qwen_small
        ids = tok.encode("The capital of France is")
        with torch.no_grad():
            logits, _ = model(torch.tensor([tok.with_bos(ids)]))
        assert tok.token_text(int(logits[0, -1].argmax())) == " Paris"

    def test_last_layer_lens_equals_output(self, qwen_small):
        """The layer-28 lens is the model's output distribution (float32 rounding only)."""
        model, tok = qwen_small
        ids = tok.encode("Paris is the capital of")
        with torch.no_grad():
            logits, _ = model(torch.tensor([tok.with_bos(ids)]))
        expected = torch.softmax(logits[0, -1, : tok.vocab_size].float(), dim=-1)
        torch.testing.assert_close(lens_distributions(model, tok, ids, len(ids) - 1)[-1], expected, atol=1e-5, rtol=0)

    def test_has_induction_heads(self, qwen_small):
        """The repeated-sequence test finds at least 3 heads scoring ≥ 0.4."""
        model, tok = qwen_small
        assert len(compute_scores(model, tok.bos_id).induction) >= 3
