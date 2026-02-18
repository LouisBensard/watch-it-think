from __future__ import annotations

import json

import pytest

from interp.induction import SEQ_LEN, THRESHOLD, compute_scores, induction_scores, repeated_sequence


@pytest.fixture(scope="module")
def openai_scores(openai_model, gpt2_tok):
    return compute_scores(openai_model, gpt2_tok.bos_id)


class TestRepeatedSequence:
    def test_two_identical_copies_of_forty_tokens(self):
        """R + R with R of length 40 drawn from [1000, 20000)."""
        seq = repeated_sequence(3)
        assert len(seq) == 2 * SEQ_LEN
        assert seq[:SEQ_LEN] == seq[SEQ_LEN:]
        assert all(1000 <= t < 20000 for t in seq)

    def test_seeded(self):
        """The same seed gives the same sequence; different seeds differ."""
        assert repeated_sequence(1) == repeated_sequence(1)
        assert repeated_sequence(1) != repeated_sequence(2)


class TestOpenAIInductionHeads:
    def test_at_least_three_induction_heads_in_layers_4_to_8(self, openai_scores):
        """OpenAI GPT-2 has ≥ 3 heads in layers 4–8 (0-indexed) scoring ≥ 0.4."""
        mid = [name for name in openai_scores.induction if 4 <= int(name.split(".")[0]) <= 8]
        assert len(mid) >= 3

    def test_scores_grid_and_list_agree(self, openai_scores):
        """12×12 scores in [0, 1]; the list holds exactly the heads ≥ 0.4, highest first."""
        scores = openai_scores.scores
        assert len(scores) == 12 and all(len(row) == 12 for row in scores)
        assert all(0.0 <= s <= 1.0 for row in scores for s in row)
        expected = {f"{l}.{h}" for l in range(12) for h in range(12) if scores[l][h] >= THRESHOLD}
        assert set(openai_scores.induction) == expected
        ranked = [scores[int(n.split(".")[0])][int(n.split(".")[1])] for n in openai_scores.induction]
        assert ranked == sorted(ranked, reverse=True)


class TestInductionCache:
    def test_computed_once_then_read_from_cache(self, tiny_model, tmp_path, monkeypatch):
        """The second call reads the JSON cache instead of recomputing."""
        import interp.induction as induction

        model = tiny_model(padded=False, block_size=128).eval()
        first = induction_scores(model, "tiny", 50256, cache_dir=tmp_path)
        monkeypatch.setattr(induction, "compute_scores", lambda _m, _b: pytest.fail("recomputed"))
        assert induction_scores(model, "tiny", 50256, cache_dir=tmp_path) == first
        assert json.loads((tmp_path / "induction" / "tiny.json").read_text())["scores"] == first.scores

    def test_cache_ignored_for_different_weights(self, tiny_model, tmp_path):
        """A cache written for other weights under the same id is recomputed."""
        induction_scores(tiny_model(padded=False, seed=0, block_size=128).eval(), "tiny", 50256, cache_dir=tmp_path)
        other = tiny_model(padded=False, seed=1, block_size=128).eval()
        assert induction_scores(other, "tiny", 50256, cache_dir=tmp_path) == compute_scores(other, 50256)

    def test_corrupt_cache_is_recomputed(self, tiny_model, tmp_path):
        """An unreadable cache file is ignored and replaced."""
        model = tiny_model(padded=False, block_size=128).eval()
        (tmp_path / "induction").mkdir()
        (tmp_path / "induction" / "tiny.json").write_text("{not json")
        assert induction_scores(model, "tiny", 50256, cache_dir=tmp_path) == compute_scores(model, 50256)
        assert json.loads((tmp_path / "induction" / "tiny.json").read_text())["scores"]

    def test_unwritable_cache_still_returns_scores(self, tiny_model, tmp_path):
        """If the cache can't be written, the scores are still returned (and a warning logged)."""
        model = tiny_model(padded=False, block_size=128).eval()
        (tmp_path / "induction").write_text("a file where the cache folder should be")
        assert induction_scores(model, "tiny", 50256, cache_dir=tmp_path) == compute_scores(model, 50256)
