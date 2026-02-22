"""Host the app on Modal: one CPU container serving the API at /api and the frontend at /.

    make deploy    # builds web/out, fills the weights volume, deploys, prints the URL
    make deploy-url

Weights (Hugging Face cache, converted GPT-2, tiktoken files) and the precomputed induction
and fact scores live in the Modal Volume `wit-models`, filled by `fill_cache` before each
deploy. The web container runs with the Hub offline, so cold starts download nothing.
"""

from __future__ import annotations

import logging
from pathlib import Path

import modal

APP_NAME = "watch-it-think"
CACHE = "/cache"
REPO_ROOT = Path(__file__).resolve().parent.parent

# Same versions as the local .venv the tests run against; torch from the CPU-only index.
PACKAGES = [
    "numpy==2.4.6",
    "tiktoken==0.14.0",
    "tokenizers==0.23.3",
    "safetensors==0.8.0",
    "huggingface_hub==2.4.0",
    "pyyaml==6.0.3",
    "fastapi==0.162.7",
    "pydantic==2.14.3",
    "uvicorn==0.54.0",
]

volume = modal.Volume.from_name("wit-models", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .uv_pip_install(*PACKAGES)
    .env(
        {
            "WIT_CACHE": CACHE,
            "HF_HOME": f"{CACHE}/hf",
            "TIKTOKEN_CACHE_DIR": f"{CACHE}/tiktoken",
            "WIT_STATIC_DIR": "/root/web",
        }
    )
    .add_local_python_source("api", "model", "interp")
    .add_local_dir(REPO_ROOT / "data", "/root/data", ignore=["*.py", "__pycache__"])
    .add_local_file(REPO_ROOT / "models.yaml", "/root/models.yaml")
    .add_local_dir(REPO_ROOT / "web" / "out", "/root/web")
)

app = modal.App(APP_NAME, image=image)


@app.function(volumes={CACHE: volume}, cpu=8, memory=32768, timeout=3600)
def fill_cache() -> None:
    """Download every model's weights and precompute its scores into the volume (idempotent)."""
    from interp.facts import fact_scores
    from interp.induction import induction_scores
    from model.registry import load_models

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    loaded = load_models()
    for model_id, item in loaded.items():
        induction_scores(item.model, model_id, item.tokenizer.bos_id)
        fact_scores(item.model, item.tokenizer, model_id)
    volume.commit()
    print(f"cache ready for {list(loaded)}")


@app.function(
    volumes={CACHE: volume},
    cpu=4,
    memory=16384,
    scaledown_window=300,  # scale to zero after 5 idle minutes
    max_containers=1,  # one container: per-model locks and caches are in-process; also caps cost
    startup_timeout=600,
    timeout=600,
    env={"HF_HUB_OFFLINE": "1", "WIT_THREADS": "4"},
)
@modal.concurrent(max_inputs=32)
@modal.asgi_app()
def web():
    from api.main import create_app

    return create_app()

