PY := .venv/bin/python
API_PORT ?= 8000
WEB_PORT ?= 3000

.PHONY: help setup dev test web-build serve fetch-weights deploy deploy-url

help:  ## List the targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-16s %s\n", $$1, $$2}'

setup:  ## Create .venv and install Python and frontend dependencies
	python3.11 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[test,demo]"
	cd web && npm ci

dev:  ## Run the API (:8000, auto-reload) and the Next.js dev server (:3000)
	@echo "API  http://localhost:$(API_PORT)/api/models"
	@echo "App  http://localhost:$(WEB_PORT)"
	@trap 'kill 0' INT TERM EXIT; \
	WIT_CORS_ORIGINS=http://localhost:$(WEB_PORT) $(PY) -m uvicorn api.main:app --reload \
		--reload-dir api --reload-dir interp --reload-dir model --port $(API_PORT) & \
	cd web && NEXT_PUBLIC_API_BASE=http://localhost:$(API_PORT) npm run dev -- --port $(WEB_PORT)

test:  ## Run the test suite (CPU only; downloads OpenAI GPT-2 once into .cache/)
	$(PY) -m pytest

web-build:  ## Build the static frontend into web/out
	cd web && npm run build

serve: web-build  ## Production-like local run: API and built frontend on one port
	WIT_STATIC_DIR=web/out $(PY) -m uvicorn api.main:app --port $(API_PORT)

fetch-weights:  ## Download and convert OpenAI's GPT-2 into .cache/models/openai-gpt2
	$(PY) -m model.convert_openai

deploy: web-build  ## Fill the Modal weights volume, deploy the app (CPU), print its URL
	$(PY) -m modal run api/modal_app.py::fill_cache
	$(PY) -m modal deploy api/modal_app.py
	@$(MAKE) --no-print-directory deploy-url

deploy-url:  ## Print the deployed app's public URL
	@$(PY) -c "import modal; print('Live at', modal.Function.from_name('watch-it-think', 'web').get_web_url())"
