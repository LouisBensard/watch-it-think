"""API smoke tests against OpenAI GPT-2."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import SlidingWindowLimiter, create_app
from model.tokenizer import BOS_TEXT, gpt2_tokenizer
from model.registry import LoadedModel, ModelSpec

MODEL = "openai-gpt2"
encode = gpt2_tokenizer().encode
PROMPT = "The capital of France is"


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    """[(event, data)] from a text/event-stream body; event defaults to 'message'."""
    events = []
    for block in body.strip().split("\n\n"):
        event, data = "message", None
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line[len("event: ") :]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: ") :])
        events.append((event, data))
    return events


@pytest.fixture(scope="module")
def results_dir(tmp_path_factory) -> Path:
    results = tmp_path_factory.mktemp("results")
    (results / f"{MODEL}.json").write_text(json.dumps({"hellaswag_acc_norm": 0.2955}))
    (results / "ablation.json").write_text(json.dumps({"variants": {"rope": {"mean": 3.3, "std": 0.01}}}))
    (results / "train").mkdir()
    (results / "train" / "main-rope.jsonl").write_text(
        json.dumps({"kind": "train", "step": 10, "tokens": 5242880, "train_loss": 9.1}) + "\n"
        + json.dumps({"kind": "val", "step": 250, "tokens": 131072000, "val_loss": 4.2}) + "\n"
    )
    return results


@pytest.fixture(scope="module")
def client(openai_model, results_dir, tmp_path_factory):
    models = {MODEL: LoadedModel(spec=ModelSpec(MODEL, "GPT-2 · OpenAI weights", "openai"), model=openai_model)}
    app = create_app(models=models, results_dir=results_dir, rate_limit=10_000, cache_dir=tmp_path_factory.mktemp("cache"))
    with TestClient(app) as c:
        yield c


def _generate(client, **overrides) -> list[tuple[str, dict]]:
    body = {"model": MODEL, "prompt": PROMPT, "max_new_tokens": 5, "temperature": 0.7, "seed": 3, **overrides}
    with client.stream("POST", "/api/generate", json=body) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        return _parse_sse(r.read().decode())


class TestModels:
    def test_lists_loaded_models(self, client):
        """GET /api/models returns the loaded models with id and label."""
        r = client.get("/api/models")
        assert r.status_code == 200
        assert r.json() == [
            {"id": MODEL, "label": "GPT-2 · OpenAI weights", "n_layer": 12, "n_head": 12,
             "steer_layers": [4, 5, 6, 7, 8], "steer_default": 6}
        ]


class TestGenerate:
    def test_streams_prompt_then_new_tokens_then_done(self, client):
        """Prompt tokens (is_prompt) first, then max_new_tokens generated tokens, then a done event."""
        events = _generate(client)
        prompt_ids = encode(PROMPT)
        prompt = [d for e, d in events if e == "message" and d["is_prompt"]]
        generated = [d for e, d in events if e == "message" and not d["is_prompt"]]
        assert [d["id"] for d in prompt] == prompt_ids
        assert len(generated) == 5
        assert events[-1][0] == "done"

    def test_same_seed_same_stream(self, client):
        """Generation is reproducible for a fixed seed."""
        assert _generate(client, seed=9) == _generate(client, seed=9)

    def test_rejects_prompt_over_256_tokens(self, client):
        """Prompts longer than 256 tokens get a 422."""
        r = client.post("/api/generate", json={"model": MODEL, "prompt": " hello" * 300})
        assert r.status_code == 422

    def test_greedy_first_token_is_the_same_for_any_seed(self, client):
        """With greedy_first, the first generated token is the model's top-1, whatever the seed."""
        first = []
        for seed in (1, 2, 3):
            events = _generate(client, seed=seed, greedy_first=True, max_new_tokens=2)
            first.append([d["id"] for e, d in events if e == "message" and not d["is_prompt"]][0])
        assert len(set(first)) == 1

    def test_rejects_more_than_40_new_tokens(self, client):
        """max_new_tokens is capped at 40."""
        r = client.post("/api/generate", json={"model": MODEL, "prompt": PROMPT, "max_new_tokens": 41})
        assert r.status_code == 422


class TestLens:
    def test_returns_twelve_layers_and_target(self, client):
        """POST /api/lens: 12 layers of top-5, a target, and its probability per layer."""
        ids = encode(PROMPT)
        r = client.post("/api/lens", json={"model": MODEL, "token_ids": ids, "position": len(ids) - 1})
        assert r.status_code == 200
        data = r.json()
        assert [layer["layer"] for layer in data["layers"]] == list(range(1, 13))
        assert all(len(layer["top"]) == 5 for layer in data["layers"])
        assert len(data["target_prob_by_layer"]) == 12
        assert data["target"] == data["layers"][-1]["top"][0]["token"]

    def test_rejects_position_out_of_range(self, client):
        """A position past the end is a 422."""
        r = client.post("/api/lens", json={"model": MODEL, "token_ids": [464, 3139], "position": 2})
        assert r.status_code == 422

    def test_rejects_token_outside_vocabulary(self, client):
        """Token ids must be in [0, 50257)."""
        r = client.post("/api/lens", json={"model": MODEL, "token_ids": [50257], "position": 0})
        assert r.status_code == 422


class TestAttention:
    def test_returns_bos_and_earlier_tokens(self, client):
        """POST /api/attention: ⟨bos⟩ plus every token up to the position, weights summing to 1."""
        ids = encode(PROMPT)
        r = client.post("/api/attention", json={"model": MODEL, "token_ids": ids, "position": 3, "layer": 5, "head": 1})
        assert r.status_code == 200
        tokens = r.json()["tokens"]
        assert [t["text"] for t in tokens] == [BOS_TEXT, "The", " capital", " of", " France"]
        assert sum(t["weight"] for t in tokens) == pytest.approx(1.0, abs=1e-4)

    def test_rejects_head_out_of_range(self, client):
        """Head 12 does not exist."""
        r = client.post("/api/attention", json={"model": MODEL, "token_ids": [464], "position": 0, "layer": 0, "head": 12})
        assert r.status_code == 422


class TestHeads:
    def test_returns_scores_grid_and_induction_heads(self, client):
        """GET /api/heads: a 12×12 score grid and the induction head names."""
        r = client.get("/api/heads", params={"model": MODEL})
        assert r.status_code == 200
        data = r.json()
        assert len(data["scores"]) == 12 and all(len(row) == 12 for row in data["scores"])
        assert "5.5" in data["induction"]


class TestInductionSequence:
    def test_returns_repeated_sequence(self, client):
        """POST /api/induction-sequence: R + R (80 tokens) with the query at the last position."""
        r = client.post("/api/induction-sequence", json={"model": MODEL, "seed": 4})
        assert r.status_code == 200
        data = r.json()
        assert len(data["token_ids"]) == 80 and data["token_ids"][:40] == data["token_ids"][40:]
        assert len(data["tokens"]) == 80
        assert data["query_position"] == 79


class TestSteer:
    def test_strength_zero_matches_baseline(self, client):
        """POST /api/steer at strength 0 returns identical baseline and steered text."""
        body = {"model": MODEL, "prompt": "This morning I", "toward": "aviation radio", "away": "cooking",
                "layer": 6, "strength": 0, "seed": 1}
        r = client.post("/api/steer", json=body)
        assert r.status_code == 200
        data = r.json()
        assert data["baseline"] == data["steered"] and data["baseline"]

    def test_rejects_strength_out_of_range(self, client):
        """Strength is limited to −8..+8."""
        body = {"model": MODEL, "prompt": "Hi", "toward": "cooking", "away": "the ocean", "layer": 6, "strength": 9}
        assert client.post("/api/steer", json=body).status_code == 422


class TestCompare:
    def test_reads_results_and_fills_live_induction_heads(self, client):
        """GET /api/compare merges results/<id>.json with live induction scores."""
        r = client.get("/api/compare")
        assert r.status_code == 200
        row = r.json()["models"][0]
        assert row["id"] == MODEL and row["loaded"] is True
        assert row["metrics"]["hellaswag_acc_norm"] == 0.2955
        assert "5.5" in [h["head"] for h in row["metrics"]["induction_heads"]]

    def test_ablation_and_training_curves(self, client):
        """The ablation summary and validation-loss curves come from results/."""
        data = client.get("/api/compare").json()
        assert data["ablation"]["variants"]["rope"]["mean"] == 3.3
        assert data["training"]["rope"] == [{"step": 250, "tokens": 131072000, "val_loss": 4.2}]
        assert data["training"]["learned"] == []


class TestErrors:
    def test_unknown_model_is_404(self, client):
        """A model id that isn't loaded gets a 404."""
        r = client.post("/api/lens", json={"model": "nope", "token_ids": [464], "position": 0})
        assert r.status_code == 404


class TestRateLimit:
    def test_limiter_blocks_then_recovers(self):
        """After `limit` hits in the window the key is blocked; it recovers once the window passes."""
        now = [0.0]
        limiter = SlidingWindowLimiter(3, window=60, clock=lambda: now[0])
        assert [limiter.allow("ip") for _ in range(4)] == [True, True, True, False]
        assert limiter.allow("other-ip")
        now[0] = 60.0
        assert limiter.allow("ip")

    def test_api_returns_429_over_limit(self, openai_model, tmp_path):
        """The 121st request within a minute from one client gets a 429."""
        models = {MODEL: LoadedModel(spec=ModelSpec(MODEL, "GPT-2", "openai"), model=openai_model)}
        app = create_app(models=models, results_dir=tmp_path, cache_dir=tmp_path, limiter_clock=lambda: 0.0)
        with TestClient(app) as c:
            codes = [c.get("/api/models").status_code for _ in range(121)]
        assert codes[:120] == [200] * 120 and codes[120] == 429


class TestSteerCache:
    def test_strength_change_reuses_vector_and_baseline(self, client, monkeypatch):
        """A second request at a new strength computes no new vector and one generation (the steered text)."""
        import api.main as main

        calls = {"vector": 0, "generate": 0}
        real_vector, real_generate = main.steering_vector, main.generate_text

        def counting_vector(*args, **kwargs):
            calls["vector"] += 1
            return real_vector(*args, **kwargs)

        def counting_generate(*args, **kwargs):
            calls["generate"] += 1
            return real_generate(*args, **kwargs)

        monkeypatch.setattr(main, "steering_vector", counting_vector)
        monkeypatch.setattr(main, "generate_text", counting_generate)
        body = {"model": MODEL, "prompt": "Today we", "toward": "the ocean", "away": "outer space", "layer": 5, "seed": 2}
        a = client.post("/api/steer", json={**body, "strength": 3}).json()
        assert calls == {"vector": 1, "generate": 1}  # the baseline; steered text is generated inside steer()
        b = client.post("/api/steer", json={**body, "strength": -3}).json()
        assert calls == {"vector": 1, "generate": 1}
        assert a["baseline"] == b["baseline"] and a["steered"] != b["steered"]

    def test_custom_concepts_keep_their_case(self):
        """Presets are matched case-insensitively; custom concepts are not merged across casings."""
        from interp.steering import canonical_concept

        assert canonical_concept("  Cooking ") == "cooking"
        assert canonical_concept("Apple") != canonical_concept("apple")


class TestRouting:
    def test_unknown_api_path_is_json_404(self, client):
        """Unknown /api paths return a JSON 404, not the static site."""
        r = client.get("/api/nope")
        assert r.status_code == 404
        assert r.headers["content-type"].startswith("application/json")


class TestCors:
    def test_rate_limited_response_has_cors_headers(self, openai_model, tmp_path, monkeypatch):
        """In cross-origin dev, a 429 still carries Access-Control-Allow-Origin so the UI can read it."""
        monkeypatch.setenv("WIT_CORS_ORIGINS", "http://localhost:3000")
        models = {MODEL: LoadedModel(spec=ModelSpec(MODEL, "GPT-2", "openai"), model=openai_model)}
        app = create_app(models=models, results_dir=tmp_path, cache_dir=tmp_path, rate_limit=1, limiter_clock=lambda: 0.0)
        with TestClient(app) as c:
            headers = {"Origin": "http://localhost:3000"}
            assert c.get("/api/models", headers=headers).status_code == 200
            r = c.get("/api/models", headers=headers)
        assert r.status_code == 429
        assert r.headers["access-control-allow-origin"] == "http://localhost:3000"


class TestCompareFacts:
    def test_live_fact_recall(self, client):
        """/api/compare reports how many of the 20 facts the loaded model knows, and its depth."""
        metrics = client.get("/api/compare").json()["models"][0]["metrics"]
        assert metrics["facts_total"] == 20 and 0 <= metrics["facts_known"] <= 20
        assert metrics["n_layer"] == 12


class TestLimits:
    def test_oversized_body_is_413(self, client):
        """Bodies over 64 KB are rejected before parsing."""
        r = client.post("/api/lens", content=b"x" * (70 * 1024), headers={"Content-Type": "application/json"})
        assert r.status_code == 413

    def test_forwarded_for_uses_the_proxy_appended_address(self):
        """Behind a trusted proxy, the client-controlled (leftmost) X-Forwarded-For entries are ignored."""
        from starlette.requests import Request

        from api.main import _client_ip

        scope = {"type": "http", "headers": [(b"x-forwarded-for", b"6.6.6.6, 203.0.113.9")], "client": ("10.0.0.1", 1)}
        assert _client_ip(Request(scope), trust_proxy=True) == "203.0.113.9"
        assert _client_ip(Request(scope), trust_proxy=False) == "10.0.0.1"

    def test_forwarded_for_split_over_header_lines(self):
        """Several X-Forwarded-For lines are one list; the proxy's (last) entry still wins."""
        from starlette.requests import Request

        from api.main import _client_ip

        headers = [(b"x-forwarded-for", b"6.6.6.6"), (b"x-forwarded-for", b"203.0.113.9")]
        scope = {"type": "http", "headers": headers, "client": ("10.0.0.1", 1)}
        assert _client_ip(Request(scope), trust_proxy=True) == "203.0.113.9"


@pytest.fixture(scope="module")
def qwen_client(qwen_small, tmp_path_factory):
    model, tok = qwen_small
    spec = ModelSpec("qwen3-0.6b", "Qwen3 · 0.6B", "qwen3:Qwen/Qwen3-0.6B-Base")
    cache = tmp_path_factory.mktemp("qcache")
    app = create_app(models={"qwen3-0.6b": LoadedModel(spec, model, tok)}, results_dir=cache, cache_dir=cache)
    with TestClient(app) as c:
        yield c, tok


class TestQwenModel:
    def test_models_report_qwen_dimensions(self, qwen_client):
        """28 layers, 16 heads, steering pills spaced around the middle."""
        c, _ = qwen_client
        info = c.get("/api/models").json()[0]
        assert (info["n_layer"], info["n_head"]) == (28, 16)
        assert info["steer_layers"] == [10, 12, 14, 16, 18] and info["steer_default"] == 14

    def test_lens_uses_the_qwen_tokenizer(self, qwen_client):
        """The lens returns 28 layers and the final top-1 " Paris" after "The capital of France is"."""
        c, tok = qwen_client
        ids = tok.encode("The capital of France is")
        data = c.post("/api/lens", json={"model": "qwen3-0.6b", "token_ids": ids, "position": len(ids) - 1}).json()
        assert len(data["layers"]) == 28
        assert data["target"] == " Paris"

    def test_rejects_ids_outside_the_qwen_vocabulary(self, qwen_client):
        """Token ids are checked against the selected model's vocabulary."""
        c, tok = qwen_client
        r = c.post("/api/lens", json={"model": "qwen3-0.6b", "token_ids": [tok.vocab_size], "position": 0})
        assert r.status_code == 422


class TestSequenceCache:
    def test_one_forward_pass_serves_every_position(self, client, monkeypatch):
        """Lens requests at different positions of the same sequence reuse one residual stack."""
        import api.main as main

        calls = []
        real = main.residual_stack
        monkeypatch.setattr(main, "residual_stack", lambda *a, **k: calls.append(1) or real(*a, **k))
        ids = encode("The quick brown fox jumps over the lazy dog")
        for position in (2, 5, 1):
            r = client.post("/api/lens", json={"model": MODEL, "token_ids": ids, "position": position})
            assert r.status_code == 200
        r = client.post("/api/lens", json={"model": MODEL, "token_ids": ids[:4], "position": 3})  # a prefix
        assert r.status_code == 200
        assert len(calls) == 1

    def test_follow_model_returns_the_model_answer(self, client):
        """follow_model makes the target the final layer's top guess, not the next token sent."""
        ids = encode(PROMPT)
        data = client.post("/api/lens", json={"model": MODEL, "token_ids": ids, "position": 1, "follow_model": True}).json()
        assert data["target_id"] == data["layers"][-1]["top"][0]["id"]
