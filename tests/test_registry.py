from __future__ import annotations

import logging

import pytest

from model.checkpoint import save_pretrained
from model.registry import UnresolvedSource, expand_env, load_models


class TestRegistry:
    def test_unresolved_models_are_skipped(self, tiny_model, tmp_path, monkeypatch, caplog):
        """Models whose weights don't resolve are skipped with a log line; the rest load."""
        monkeypatch.delenv("WIT_TEST_UNSET_USER", raising=False)
        save_pretrained(tiny_model(padded=False), tmp_path / "tiny")
        registry = tmp_path / "models.yaml"
        registry.write_text(
            f"- id: local\n  label: Local\n  source: {tmp_path / 'tiny'}\n"
            "- id: missing\n  label: Missing\n  source: hf:${WIT_TEST_UNSET_USER}/nothing\n"
        )
        with caplog.at_level(logging.WARNING, logger="model.registry"):
            loaded = load_models(registry)
        assert list(loaded) == ["local"]
        assert "skipping model missing" in caplog.text

    def test_expand_env_substitutes(self, monkeypatch):
        """${VAR} is replaced by its value."""
        monkeypatch.setenv("WIT_TEST_USER", "someone")
        assert expand_env("hf:${WIT_TEST_USER}/repo") == "hf:someone/repo"

    def test_expand_env_rejects_unset(self, monkeypatch):
        """An unset variable raises UnresolvedSource."""
        monkeypatch.delenv("WIT_TEST_UNSET_USER", raising=False)
        with pytest.raises(UnresolvedSource):
            expand_env("hf:${WIT_TEST_UNSET_USER}/repo")
