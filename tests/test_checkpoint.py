from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import load_file

from model.checkpoint import (
    clean_state_dict,
    export_training_checkpoint,
    load_pretrained,
    model_from_training_checkpoint,
    load_training_checkpoint,
    save_pretrained,
    save_training_checkpoint,
)
from model.gpt import GPT2_VOCAB_SIZE

POS_ENCODINGS = ["learned", "rope"]
CONFIG_FIELDS = {"n_layer", "n_head", "n_embd", "vocab_size", "block_size", "pos_encoding", "rope_theta"}


def _logits(model, ids):
    with torch.no_grad():
        return model.eval()(ids)[0][..., :GPT2_VOCAB_SIZE]


class TestExportRoundTrip:
    @pytest.mark.parametrize("pos_encoding", POS_ENCODINGS)
    def test_training_checkpoint_to_export_preserves_logits(self, tiny_model, token_batch, tmp_path, pos_encoding):
        """padded training ckpt → exported folder → load gives the same real-vocab logits."""
        model = tiny_model(pos_encoding, padded=True)
        save_training_checkpoint(tmp_path / "ckpt.pt", model, {"step": 5})
        export_training_checkpoint(tmp_path / "ckpt.pt", tmp_path / "export")
        loaded = load_pretrained(tmp_path / "export")
        ids = token_batch[:, :-1]
        torch.testing.assert_close(_logits(loaded, ids), _logits(model, ids), atol=0, rtol=0)

    def test_export_unpads_vocabulary(self, tiny_model, tmp_path):
        """The exported embedding has 50257 rows and the tied head is stored once."""
        save_training_checkpoint(tmp_path / "ckpt.pt", tiny_model(padded=True), {"step": 1})
        out = export_training_checkpoint(tmp_path / "ckpt.pt", tmp_path / "export")
        tensors = load_file(str(out / "model.safetensors"))
        assert tensors["transformer.wte.weight"].shape == (GPT2_VOCAB_SIZE, 64)
        assert "lm_head.weight" not in tensors

    def test_exported_config_fields(self, tiny_model, tmp_path):
        """config.json holds exactly the spec's fields, with the real vocab size."""
        out = save_pretrained(tiny_model("rope", padded=True), tmp_path / "export")
        cfg = json.loads((out / "config.json").read_text())
        assert set(cfg) == CONFIG_FIELDS
        assert cfg["vocab_size"] == GPT2_VOCAB_SIZE
        assert cfg["pos_encoding"] == "rope"
        assert cfg["rope_theta"] == 10000.0


class TestTrainingCheckpoint:
    def test_resume_restores_weights_and_state(self, tiny_model, tmp_path):
        """A training checkpoint restores the padded model and the extra state."""
        model = tiny_model("rope", padded=True, seed=3)
        save_training_checkpoint(tmp_path / "ckpt.pt", model, {"step": 42, "data_position": [1, 2]})
        ckpt = load_training_checkpoint(tmp_path / "ckpt.pt")
        restored = model_from_training_checkpoint(ckpt)
        assert ckpt["step"] == 42 and ckpt["data_position"] == [1, 2]
        for (k1, v1), (k2, v2) in zip(model.state_dict().items(), restored.state_dict().items()):
            assert k1 == k2
            torch.testing.assert_close(v1, v2, atol=0, rtol=0)

    def test_no_tmp_file_left_behind(self, tiny_model, tmp_path):
        """A successful save leaves only the checkpoint file."""
        save_training_checkpoint(tmp_path / "ckpt.pt", tiny_model(), {"step": 0})
        assert sorted(p.name for p in tmp_path.iterdir()) == ["ckpt.pt"]

    def test_interrupted_save_keeps_previous_checkpoint(self, tiny_model, tmp_path, monkeypatch):
        """A save that dies mid-write leaves the previous checkpoint intact and loadable."""
        import model.checkpoint as checkpoint

        target = tmp_path / "ckpt.pt"
        save_training_checkpoint(target, tiny_model(), {"step": 1})

        def dying_save(obj, f):
            with open(f, "wb") as fh:
                fh.write(b"partial")
            raise RuntimeError("preempted")

        monkeypatch.setattr(checkpoint.torch, "save", dying_save)
        with pytest.raises(RuntimeError, match="preempted"):
            save_training_checkpoint(target, tiny_model(), {"step": 2})
        monkeypatch.undo()
        assert load_training_checkpoint(target)["step"] == 1


class TestCleanStateDict:
    @pytest.mark.parametrize("prefix", ["_orig_mod.", "module.", "module._orig_mod.", "_orig_mod.module."])
    def test_wrapper_prefixes_are_stripped(self, prefix):
        """torch.compile and DDP prefixes are removed from parameter names."""
        sd = {f"{prefix}transformer.wte.weight": torch.zeros(1)}
        assert list(clean_state_dict(sd)) == ["transformer.wte.weight"]
