PY := .venv/bin/python

.PHONY: test fetch-weights

## Run the test suite (CPU only). Downloads OpenAI GPT-2 once into .cache/.
test:
	$(PY) -m pytest

## Download and convert OpenAI's GPT-2 weights into .cache/models/openai-gpt2
fetch-weights:
	$(PY) -m model.convert_openai
