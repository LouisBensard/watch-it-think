from __future__ import annotations

import pytest
import torch

from model.gpt import GPT, GPT2_VOCAB_SIZE, apply_rope, rope_tables

POS_ENCODINGS = ["learned", "rope"]


class TestOverfit:
    @pytest.mark.parametrize("pos_encoding", POS_ENCODINGS)
    def test_tiny_model_overfits_one_batch(self, tiny_model, token_batch, pos_encoding):
        """A 2-layer, d_model 64 model memorises one batch in 200 CPU steps."""
        model = tiny_model(pos_encoding)
        x, y = token_batch[:, :-1], token_batch[:, 1:]
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
        _, initial = model(x, y)
        for _ in range(200):
            opt.zero_grad(set_to_none=True)
            _, loss = model(x, y)
            loss.backward()
            opt.step()
        assert initial.item() > 10.0
        assert loss.item() < 0.05


class TestAttentionCapture:
    @pytest.mark.parametrize("pos_encoding", POS_ENCODINGS)
    def test_explicit_attention_matches_sdpa(self, tiny_model, token_batch, pos_encoding):
        """The explicit softmax(QKᵀ/√d + mask) path gives the same logits as SDPA."""
        model = tiny_model(pos_encoding).eval()
        x = token_batch[:, :-1]
        with torch.no_grad():
            fast, _ = model(x)
            model.set_attention_capture(True)
            explicit, _ = model(x)
        real = slice(0, GPT2_VOCAB_SIZE)
        torch.testing.assert_close(explicit[..., real], fast[..., real], atol=1e-5, rtol=1e-5)


class TestPaddedVocabulary:
    def test_padded_logits_are_masked(self, tiny_model, token_batch):
        """Logits for the padding rows (50257..50303) are -inf; real ones are finite."""
        model = tiny_model("learned", padded=True).eval()
        with torch.no_grad():
            logits, _ = model(token_batch[:, :-1])
        assert logits.shape[-1] == 50304
        assert torch.isneginf(logits[..., GPT2_VOCAB_SIZE:]).all()
        assert torch.isfinite(logits[..., :GPT2_VOCAB_SIZE]).all()


class TestStructure:
    def test_output_layer_is_tied_to_embedding(self, tiny_model):
        """lm_head and wte share one tensor."""
        model = tiny_model()
        assert model.lm_head.weight is model.transformer.wte.weight

    def test_rope_model_has_no_position_embedding(self, tiny_model):
        """The RoPE variant has no wpe; the learned variant does."""
        assert "wpe" not in tiny_model("rope").transformer
        assert "wpe" in tiny_model("learned").transformer

    def test_variants_differ_only_by_wpe(self, tiny_model):
        """Parameter names match except transformer.wpe.weight."""
        learned = set(tiny_model("learned").state_dict())
        rope = set(tiny_model("rope").state_dict())
        assert learned - rope == {"transformer.wpe.weight"}
        assert rope - learned == set()

    def test_gpt2_small_parameter_count(self):
        """GPT-2 small with learned positions has 124,439,808 parameters (tied head counted once)."""
        from model.gpt import GPTConfig

        assert GPT(GPTConfig()).num_params() == 124_439_808


class TestRope:
    def test_scores_depend_only_on_relative_position(self):
        """q·k after rotation is the same for positions (m, n) and (m + s, n + s)."""
        g = torch.Generator().manual_seed(0)
        head_dim = 16
        cos, sin = rope_tables(head_dim, block_size=64, theta=10000.0)
        q = torch.randn(head_dim, generator=g)
        k = torch.randn(head_dim, generator=g)

        def score(m: int, n: int) -> torch.Tensor:
            qm = apply_rope(q.view(1, 1, 1, -1), cos[m : m + 1], sin[m : m + 1])
            kn = apply_rope(k.view(1, 1, 1, -1), cos[n : n + 1], sin[n : n + 1])
            return (qm * kn).sum()

        torch.testing.assert_close(score(10, 3), score(40, 33), atol=1e-5, rtol=1e-5)

    def test_forward_uses_the_rotation_tables(self, tiny_model, token_batch):
        """Replacing the tables with an identity rotation changes the RoPE model's logits."""
        model = tiny_model("rope").eval()
        x = token_batch[:, :-1]
        with torch.no_grad():
            rotated, _ = model(x)
            model.rope_cos.fill_(1.0)
            model.rope_sin.zero_()
            unrotated, _ = model(x)
        real = slice(0, GPT2_VOCAB_SIZE)
        assert (rotated[..., real] - unrotated[..., real]).abs().max() > 1e-3

    def test_rotation_applied_to_q_and_k_in_every_block(self, tiny_model, token_batch, monkeypatch):
        """forward() rotates exactly two (B, n_head, T, head_dim) tensors, q and k, per block."""
        import model.gpt as gpt

        calls: list[tuple[int, ...]] = []
        original = gpt.apply_rope

        def recording(x, cos, sin):
            calls.append(tuple(x.shape))
            assert cos.shape == (x.shape[2], x.shape[3])
            return original(x, cos, sin)

        monkeypatch.setattr(gpt, "apply_rope", recording)
        model = tiny_model("rope").eval()
        x = token_batch[:, :-1]
        with torch.no_grad():
            model(x)
        cfg = model.config
        assert calls == [(x.shape[0], cfg.n_head, x.shape[1], cfg.head_dim)] * (2 * cfg.n_layer)


class TestGenerate:
    def test_same_seed_same_tokens(self, tiny_model, token_batch):
        """Sampling is reproducible with a seeded generator."""
        model = tiny_model("rope").eval()
        prompt = token_batch[:1, :8]
        a = list(model.generate(prompt, 10, generator=torch.Generator().manual_seed(7)))
        b = list(model.generate(prompt, 10, generator=torch.Generator().manual_seed(7)))
        assert a == b
        assert len(a) == 10
        assert all(0 <= t < GPT2_VOCAB_SIZE for t in a)
