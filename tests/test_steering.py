from __future__ import annotations

import pytest
import torch

from interp.steering import TEMPLATES, concept_sentences, presets, steer, steering_vector

EXPECTED_PRESETS = {"aviation radio", "cooking", "sports commentary", "legal contracts", "the ocean", "outer space"}


class TestConcepts:
    def test_six_presets_of_24_unique_sentences(self):
        """concepts.json has the 6 spec'd concepts, each with 24 distinct sentences."""
        data = presets()
        assert set(data) == EXPECTED_PRESETS
        for sentences in data.values():
            assert len(sentences) == 24 and len(set(sentences)) == 24

    def test_preset_lookup_ignores_case_and_spaces(self):
        """'  Cooking ' resolves to the cooking preset."""
        assert concept_sentences("  Cooking ") == presets()["cooking"]

    def test_free_text_fills_twelve_templates(self):
        """A custom concept is inserted into the 12 templates."""
        sentences = concept_sentences("volcanoes")
        assert len(TEMPLATES) == 12 and len(sentences) == 12
        assert all("volcanoes" in s for s in sentences)


class TestSteeringVector:
    def test_direction_is_unit_length(self, openai_model, gpt2_tok):
        """The direction is normalised; the toward−away gap is positive."""
        direction, mean_norm = steering_vector(openai_model, gpt2_tok, "aviation radio", "cooking", 6)
        assert direction.shape == (768,)
        assert float(direction.norm()) == pytest.approx(1.0, abs=1e-5)
        assert mean_norm > 0

    def test_swapping_toward_and_away_flips_direction(self, openai_model, gpt2_tok):
        """direction(a, b) = −direction(b, a)."""
        d1, _ = steering_vector(openai_model, gpt2_tok, "the ocean", "outer space", 5)
        d2, _ = steering_vector(openai_model, gpt2_tok, "outer space", "the ocean", 5)
        torch.testing.assert_close(d1, -d2)


class TestSteer:
    def test_strength_zero_equals_baseline(self, openai_model, gpt2_tok):
        """At strength 0 the steered text is exactly the baseline text."""
        result = steer(openai_model, gpt2_tok, "This morning I", "aviation radio", "cooking", 6, 0, seed=11, max_new_tokens=12)
        assert result.steered == result.baseline
        assert len(result.baseline) > 0

    def test_strong_steering_changes_text(self, openai_model, gpt2_tok):
        """At strength 8 toward cooking the greedy text changes and mentions cooking."""
        result = steer(openai_model, gpt2_tok, "This morning I", "cooking", "legal contracts", 6, 8, seed=0, max_new_tokens=12)
        assert result.steered != result.baseline
        assert "butter" in result.steered

    def test_rejects_out_of_range_strength(self, openai_model, gpt2_tok):
        """Strength is limited to [-8, 8]."""
        with pytest.raises(ValueError):
            steer(openai_model, gpt2_tok, "Hi", "cooking", "the ocean", 6, 9, seed=0, max_new_tokens=1)
