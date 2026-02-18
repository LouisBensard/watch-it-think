"""FastAPI app: the JSON API under /api, and optionally the static frontend at /.

Run locally:  .venv/bin/uvicorn api.main:app --reload --port 8000

Environment:
  WIT_MODELS        path to models.yaml (default: repo models.yaml)
  WIT_RESULTS       results directory read by /api/compare (default: repo results/)
  WIT_STATIC_DIR    serve this folder (the Next.js export) at / when set
  WIT_CORS_ORIGINS  comma-separated origins allowed to call the API (dev: http://localhost:3000)
  WIT_TRUST_PROXY   "1" when behind one trusted proxy: rate-limit by the address that proxy
                    appended (the last X-Forwarded-For entry; earlier entries are client-controlled)
  WIT_THREADS       torch CPU threads (default: torch's choice)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import torch
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from api.schemas import (
    MAX_PROMPT_TOKENS,
    AttentionRequest,
    AttentionResponse,
    GenerateRequest,
    HeadsResponse,
    InductionSequenceRequest,
    InductionSequenceResponse,
    LensRequest,
    LensResponse,
    ModelInfo,
    SteerRequest,
    SteerResponse,
)
from interp.attention import attention_from, attention_pattern
from interp.facts import FactScores, fact_scores
from interp.induction import InductionScores, induction_scores, repeated_sequence
from interp.logit_lens import logit_lens, residual_stack
from interp.steering import canonical_concept, generate_text, steer, steering_vector
from model.registry import DEFAULT_REGISTRY, LoadedModel, read_specs, load_models

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
RATE_LIMIT_PER_MINUTE = 120
MAX_BODY_BYTES = 64 * 1024  # every valid request is a few KB at most
STEER_CACHE_SIZE = 128
# Forward passes kept per model. For Qwen3-1.7B: ~12 MB for an 80-token sequence, up to ~200 MB
# (residuals + float32 attention) for the longest allowed one (296 tokens).
SEQUENCE_CACHE_SIZE = 3
INDUCTION_UI_SEED = 0
STEER_NEW_TOKENS = 24  # long enough to read the topic, short enough to stay on it
T = TypeVar("T")


class SlidingWindowLimiter:
    """At most `limit` requests per `window` seconds per key."""

    def __init__(self, limit: int, window: float = 60.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.limit = limit
        self.window = window
        self.clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self.clock()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            if len(self._hits) > 10_000:  # drop idle keys so memory stays bounded
                for k in [k for k, v in self._hits.items() if not v or now - v[-1] >= self.window]:
                    del self._hits[k]
            return True


@dataclass
class ModelEntry:
    loaded: LoadedModel
    lock: threading.Lock = field(default_factory=threading.Lock)
    heads: InductionScores | None = None
    facts: FactScores | None = None
    steer_cache: OrderedDict[tuple, tuple[torch.Tensor, float]] = field(default_factory=OrderedDict)
    baseline_cache: OrderedDict[tuple, list[int]] = field(default_factory=OrderedDict)
    # token ids -> {"resid": residual stack, "attn": attention pattern}; see cached_pass().
    sequence_cache: OrderedDict[tuple[int, ...], dict[str, torch.Tensor]] = field(default_factory=OrderedDict)

    def cached_pass(self, ids: list[int], kind: str, compute: Callable[[list[int]], torch.Tensor]) -> torch.Tensor:
        """One forward pass serves every position: attention is causal, so a cached result for
        any sequence that starts with `ids` is reused. Call with the model lock held."""
        n = len(ids)
        for key in reversed(self.sequence_cache):
            item = self.sequence_cache[key]
            if kind in item and len(key) >= n and list(key[:n]) == ids:
                self.sequence_cache.move_to_end(key)
                return item[kind]
        value = compute(ids)
        self.sequence_cache.setdefault(tuple(ids), {})[kind] = value
        self.sequence_cache.move_to_end(tuple(ids))
        while len(self.sequence_cache) > SEQUENCE_CACHE_SIZE:
            self.sequence_cache.popitem(last=False)
        return value

    @property
    def model(self):
        return self.loaded.model

    @property
    def tok(self):
        return self.loaded.tokenizer


def _client_ip(request: Request, trust_proxy: bool) -> str:
    if trust_proxy:
        forwarded = ",".join(request.headers.getlist("x-forwarded-for"))
        if forwarded:
            # The trusted proxy appends the address it saw; anything before it came from the client.
            return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def _sse(data: dict[str, Any], event: str | None = None) -> str:
    prefix = f"event: {event}\n" if event else ""
    return f"{prefix}data: {json.dumps(data)}\n\n"


def _read_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(f"could not read {path}: {exc}")
        return None


def _read_val_curve(path: Path) -> list[dict[str, float]]:
    """Validation-loss points from a training log (JSON lines with kind == "val")."""
    points: list[dict[str, float]] = []
    try:
        lines = path.read_text().splitlines()
    except FileNotFoundError:
        return points
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("kind") == "val":
            points.append({"step": row["step"], "tokens": row["tokens"], "val_loss": row["val_loss"]})
    return points


def create_app(
    models: dict[str, LoadedModel] | None = None,
    registry_path: str | os.PathLike | None = None,
    results_dir: str | os.PathLike | None = None,
    rate_limit: int = RATE_LIMIT_PER_MINUTE,
    limiter_clock: Callable[[], float] = time.monotonic,
    static_dir: str | os.PathLike | None = None,
    cache_dir: str | os.PathLike | None = None,
) -> FastAPI:
    """Build the app. `models` skips registry loading (tests pass preloaded models)."""
    registry = Path(registry_path or os.environ.get("WIT_MODELS", DEFAULT_REGISTRY))
    results = Path(results_dir or os.environ.get("WIT_RESULTS", REPO_ROOT / "results"))
    static = static_dir or os.environ.get("WIT_STATIC_DIR")
    trust_proxy = os.environ.get("WIT_TRUST_PROXY") == "1"
    limiter = SlidingWindowLimiter(rate_limit, clock=limiter_clock)
    entries: dict[str, ModelEntry] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if not logging.getLogger().handlers:
            logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
        if threads := os.environ.get("WIT_THREADS"):
            torch.set_num_threads(int(threads))
        loaded = models if models is not None else await run_in_threadpool(load_models, registry)
        for model_id, item in loaded.items():
            entry = ModelEntry(loaded=item)
            try:
                entry.heads = await run_in_threadpool(induction_scores, item.model, model_id, item.tokenizer.bos_id, cache_dir)
                entry.facts = await run_in_threadpool(fact_scores, item.model, item.tokenizer, model_id, cache_dir)
                # The UI's "Run induction test" always uses seed 0: precompute that sequence's
                # attention so the first head shown appears at once.
                seq = repeated_sequence(INDUCTION_UI_SEED)
                await run_in_threadpool(
                    entry.cached_pass, seq, "attn", lambda ids, m=item: attention_pattern(m.model, m.tokenizer, ids)
                )
            except Exception:  # noqa: BLE001 - serve the model anyway; /api/heads retries lazily
                logger.exception(f"precomputing scores for {model_id} failed")
            entries[model_id] = entry
        logger.info(f"serving models: {list(entries)}")
        yield
        entries.clear()

    app = FastAPI(title="Watch It Think", lifespan=lifespan)

    @app.middleware("http")
    async def body_size_middleware(request: Request, call_next):
        """Reject oversized bodies before they are read and parsed (413)."""
        if request.method in ("POST", "PUT", "PATCH"):
            length = request.headers.get("content-length")
            if length is None and request.headers.get("transfer-encoding"):
                return JSONResponse({"detail": "Content-Length is required."}, status_code=411)
            if length is not None and (not length.isdigit() or int(length) > MAX_BODY_BYTES):
                return JSONResponse({"detail": f"Request body over {MAX_BODY_BYTES} bytes."}, status_code=413)
        return await call_next(request)

    @app.middleware("http")
    async def rate_limit_middleware(request: Request, call_next):
        if request.url.path.startswith("/api/") and request.method != "OPTIONS":
            if not limiter.allow(_client_ip(request, trust_proxy)):
                return JSONResponse(
                    {"detail": f"Rate limit: {rate_limit} requests per minute. Try again shortly."},
                    status_code=429,
                    headers={"Retry-After": "10"},
                )
        return await call_next(request)

    # Added after the rate limiter so CORS is the outer layer and 429s carry CORS headers too.
    if origins := os.environ.get("WIT_CORS_ORIGINS"):
        app.add_middleware(
            CORSMiddleware,
            allow_origins=[o.strip() for o in origins.split(",") if o.strip()],
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )

    def check_token_ids(entry: ModelEntry, ids: list[int]) -> None:
        vocab = entry.tok.vocab_size
        if any(not 0 <= t < vocab for t in ids):
            raise HTTPException(status_code=422, detail=f"token ids must be in [0, {vocab}) for this model")

    def get_entry(model_id: str) -> ModelEntry:
        entry = entries.get(model_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"unknown or unloaded model {model_id!r}")
        return entry

    async def run_locked(entry: ModelEntry, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        def call() -> T:
            with entry.lock, torch.inference_mode():
                return fn(*args, **kwargs)

        try:
            return await run_in_threadpool(call)
        except (IndexError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    def check_prompt(entry: ModelEntry, prompt: str) -> list[int]:
        ids = entry.tok.encode(prompt)
        if not ids:
            raise HTTPException(status_code=422, detail="prompt is empty")
        if len(ids) > MAX_PROMPT_TOKENS:
            raise HTTPException(status_code=422, detail=f"prompt is {len(ids)} tokens; the limit is {MAX_PROMPT_TOKENS}")
        return ids

    @app.get("/api/models", response_model=list[ModelInfo])
    async def list_models() -> list[ModelInfo]:
        infos = []
        for mid, e in entries.items():
            layers, default = e.loaded.steering_layers()
            infos.append(
                ModelInfo(
                    id=mid, label=e.loaded.spec.label, n_layer=e.loaded.n_layer, n_head=e.loaded.n_head,
                    steer_layers=layers, steer_default=default,
                )
            )
        return infos

    @app.post("/api/generate")
    async def generate(req: GenerateRequest) -> StreamingResponse:
        entry = get_entry(req.model)
        prompt_ids = check_prompt(entry, req.prompt)
        tok = entry.tok
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        stop = threading.Event()

        def worker() -> None:
            try:
                with entry.lock, torch.inference_mode():
                    model = entry.model
                    device = next(model.parameters()).device
                    ids = torch.tensor([tok.with_bos(prompt_ids)], device=device)
                    generator = torch.Generator(device=device).manual_seed(req.seed)
                    tokens = model.generate(
                        ids, req.max_new_tokens, temperature=req.temperature, generator=generator,
                        greedy_first=req.greedy_first,
                    )
                    for token in tokens:
                        if stop.is_set():
                            break
                        loop.call_soon_threadsafe(queue.put_nowait, ("token", token))
                loop.call_soon_threadsafe(queue.put_nowait, ("done", None))
            except Exception as exc:  # noqa: BLE001 - reported to the client as an error event
                logger.exception("generation failed")
                loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc)))

        async def events() -> AsyncIterator[str]:
            for t in prompt_ids:
                yield _sse({"id": t, "text": tok.token_text(t), "is_prompt": True})
            loop.run_in_executor(None, worker)
            try:
                while True:
                    kind, value = await queue.get()
                    if kind == "token":
                        yield _sse({"id": value, "text": tok.token_text(value), "is_prompt": False})
                    elif kind == "done":
                        yield _sse({}, event="done")
                        return
                    else:
                        yield _sse({"detail": value}, event="error")
                        return
            finally:
                stop.set()  # also stops the worker when the client disconnects

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/lens", response_model=LensResponse)
    async def lens(req: LensRequest) -> dict[str, Any]:
        entry = get_entry(req.model)
        check_token_ids(entry, req.token_ids)
        if req.position >= len(req.token_ids):
            raise HTTPException(status_code=422, detail=f"position must be 0..{len(req.token_ids) - 1}")

        def run() -> Any:
            resid = entry.cached_pass(req.token_ids, "resid", lambda ids: residual_stack(entry.model, entry.tok, ids))
            return logit_lens(
                entry.model, entry.tok, req.token_ids, req.position, resid=resid, follow_model=req.follow_model
            )

        result = await run_locked(entry, run)
        return asdict(result)

    @app.post("/api/attention", response_model=AttentionResponse)
    async def attention(req: AttentionRequest) -> dict[str, Any]:
        entry = get_entry(req.model)
        check_token_ids(entry, req.token_ids)
        if req.position >= len(req.token_ids):
            raise HTTPException(status_code=422, detail=f"position must be 0..{len(req.token_ids) - 1}")

        def run() -> Any:
            pattern = entry.cached_pass(req.token_ids, "attn", lambda ids: attention_pattern(entry.model, entry.tok, ids))
            return attention_from(
                entry.model, entry.tok, req.token_ids, req.position, req.layer, req.head, pattern=pattern
            )

        tokens = await run_locked(entry, run)
        return {"tokens": [asdict(t) for t in tokens]}

    @app.get("/api/heads", response_model=HeadsResponse)
    async def heads(model: str = Query(min_length=1, max_length=64)) -> dict[str, Any]:
        entry = get_entry(model)
        if entry.heads is None:
            entry.heads = await run_locked(entry, induction_scores, entry.model, model, entry.tok.bos_id, cache_dir)
        return asdict(entry.heads)

    @app.post("/api/induction-sequence", response_model=InductionSequenceResponse)
    async def induction_sequence(req: InductionSequenceRequest) -> dict[str, Any]:
        entry = get_entry(req.model)
        ids = repeated_sequence(req.seed)
        return {"token_ids": ids, "tokens": [entry.tok.token_text(t) for t in ids], "query_position": len(ids) - 1}

    @app.post("/api/steer", response_model=SteerResponse)
    async def steer_endpoint(req: SteerRequest) -> dict[str, Any]:
        entry = get_entry(req.model)
        if req.layer > entry.model.config.n_layer:
            raise HTTPException(status_code=422, detail=f"layer must be 1..{entry.model.config.n_layer}")
        check_prompt(entry, req.prompt)
        tok = entry.tok

        def run() -> dict[str, Any]:
            # Presets match case-insensitively; custom concepts keep their case (GPT-2 is case-sensitive).
            key = (canonical_concept(req.toward), canonical_concept(req.away), req.layer)
            vector = entry.steer_cache.get(key)
            if vector is None:
                vector = steering_vector(entry.model, tok, req.toward, req.away, req.layer)
                entry.steer_cache[key] = vector
                if len(entry.steer_cache) > STEER_CACHE_SIZE:
                    entry.steer_cache.popitem(last=False)
            else:
                entry.steer_cache.move_to_end(key)
            # The baseline depends only on prompt and seed, so slider moves reuse it.
            baseline_key = (req.prompt, req.seed)
            baseline_ids = entry.baseline_cache.get(baseline_key)
            if baseline_ids is None:
                baseline_ids = generate_text(entry.model, tok, tok.encode(req.prompt), STEER_NEW_TOKENS, req.seed)
                entry.baseline_cache[baseline_key] = baseline_ids
                if len(entry.baseline_cache) > STEER_CACHE_SIZE:
                    entry.baseline_cache.popitem(last=False)
            else:
                entry.baseline_cache.move_to_end(baseline_key)
            result = steer(
                entry.model, tok, req.prompt, req.toward, req.away, req.layer, req.strength, req.seed,
                max_new_tokens=STEER_NEW_TOKENS, scale=entry.loaded.spec.steer_scale,
                vector=vector, baseline_ids=baseline_ids,
            )
            return asdict(result)

        return await run_locked(entry, run)

    @app.get("/api/compare")
    async def compare() -> dict[str, Any]:
        specs = read_specs(registry) if models is None else [m.spec for m in models.values()]
        rows = []
        for spec in specs:
            metrics = _read_json(results / f"{spec.id}.json")
            entry = entries.get(spec.id)
            if entry is not None and entry.facts is not None:
                # Live logit-lens recall on data/factual_prompts.json.
                metrics = dict(metrics or {})
                metrics.setdefault("facts_known", entry.facts.known)
                metrics.setdefault("facts_total", entry.facts.total)
                metrics.setdefault("paris_layer", entry.facts.mean_first_layer)
            if entry is not None:
                metrics = dict(metrics or {})
                metrics.setdefault("n_layer", entry.loaded.n_layer)
                metrics.setdefault("params_m", round(sum(p.numel() for p in entry.model.parameters()) / 1e6))
            if entry is not None and entry.heads is not None:
                # Live scores fill in induction heads before the eval has been run.
                metrics = dict(metrics or {})
                metrics.setdefault(
                    "induction_heads",
                    [{"head": h, "score": entry.heads.scores[int(h.split(".")[0])][int(h.split(".")[1])]}
                     for h in entry.heads.induction],
                )
            rows.append({"id": spec.id, "label": spec.label, "loaded": entry is not None, "metrics": metrics})
        training = {
            variant: _read_val_curve(results / "train" / f"main-{variant}.jsonl") for variant in ("learned", "rope")
        }
        return {"models": rows, "ablation": _read_json(results / "ablation.json"), "training": training}

    @app.api_route("/api/{rest:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"], include_in_schema=False)
    async def unknown_api(rest: str) -> None:
        """Unknown /api paths get a JSON 404 instead of falling through to the static site."""
        raise HTTPException(status_code=404, detail=f"no such endpoint: /api/{rest}")

    if static and Path(static).is_dir():
        app.mount("/", StaticFiles(directory=static, html=True), name="static")

    return app


app = create_app()
