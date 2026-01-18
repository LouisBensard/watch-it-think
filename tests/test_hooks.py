from __future__ import annotations

import pytest
import torch

from interp.hooks import Steer, trace


class TestTrace:
    def test_records_residual_after_every_block(self, tiny_model, token_batch):
        """One (B, T, d_model) residual per block; the last one feeds the unembedding."""
        model = tiny_model("rope").eval()
        x = token_batch[:, :-1]
        with torch.no_grad(), trace(model) as t:
            logits, _ = model(x)
        assert [r.shape for r in t.residuals] == [x.shape + (64,)] * 2
        torch.testing.assert_close(model.unembed(t.residual(2)), logits)

    def test_attention_only_when_requested(self, tiny_model, token_batch):
        """Attention is captured with attention=True and absent otherwise."""
        model = tiny_model().eval()
        x = token_batch[:, :-1]
        with torch.no_grad(), trace(model, attention=True) as t:
            model(x)
        assert t.attention(1).shape == (x.shape[0], 4, x.shape[1], x.shape[1])
        with torch.no_grad(), trace(model) as t:
            model(x)
        with pytest.raises(RuntimeError):
            t.attention(0)

    def test_hooks_and_capture_flag_are_removed_on_exit(self, tiny_model, token_batch):
        """After the context exits, no hooks remain and SDPA is used again."""
        model = tiny_model().eval()
        with torch.no_grad(), trace(model, attention=True, steer=Steer(1, torch.ones(64))):
            model(token_batch[:, :-1])
        for block in model.blocks:
            assert not block._forward_hooks
            assert not block.attn.probs._forward_hooks
            assert block.attn.capture is False


class TestSteerHook:
    def test_vector_is_added_at_every_position(self, tiny_model, token_batch):
        """The residual after the steered block equals the unsteered one plus the vector."""
        model = tiny_model().eval()
        x = token_batch[:, :-1]
        vector = torch.randn(64, generator=torch.Generator().manual_seed(0))
        with torch.no_grad(), trace(model) as plain:
            model(x)
        with torch.no_grad(), trace(model, steer=Steer(1, vector)) as steered:
            model(x)
        torch.testing.assert_close(steered.residual(1), plain.residual(1) + vector)

    def test_rejects_out_of_range_layer(self, tiny_model):
        """Steering layers are 1-indexed and bounded by n_layer."""
        model = tiny_model()
        with pytest.raises(ValueError), trace(model, steer=Steer(0, torch.zeros(64))):
            pass
