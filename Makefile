.PHONY: install install-asr setup models stand api demo wer threshold scenarios test lint smoke

# Настройки берутся из .env, если он есть. В автопроверке его нет, там переменные задаёт compose.
RUN = uv run $(if $(wildcard .env),--env-file .env,)
STAND_PORT ?= 8100
API_PORT ?= 8000

# Модели для локального запуска: голос Piper скачивается в models/,
# LLM и эмбеддинги ставятся в Ollama.
VOICE_URL = https://huggingface.co/rhasspy/piper-voices/resolve/main/ru/ru_RU/denis/medium

install:
	uv sync

install-asr:
	uv sync --group asr

setup: install

models:
	mkdir -p models
	curl -sSfL -o models/ru_RU-denis-medium.onnx $(VOICE_URL)/ru_RU-denis-medium.onnx
	curl -sSfL -o models/ru_RU-denis-medium.onnx.json $(VOICE_URL)/ru_RU-denis-medium.onnx.json
	ollama pull qwen3:1.7b
	ollama pull qwen3-embedding:0.6b

stand:
	$(RUN) uvicorn stand.server:app --host 127.0.0.1 --port $(STAND_PORT) --log-level warning

api:
	$(RUN) uvicorn voice.app:app --host 127.0.0.1 --port $(API_PORT) --log-level warning

# Страница с микрофоном на :8300 для разговора с ассистентом голосом, нужны stand и api.
demo:
	$(RUN) python demo/server.py

wer:
	$(RUN) python -m scripts.wer

threshold:
	$(RUN) python -m scripts.tune_threshold

scenarios:
	$(RUN) python -m scripts.run_scenarios

smoke:
	$(RUN) python tests/smoke.py $(SMOKE_GROUPS)

test:
	uv run pytest

lint:
	uv run ruff check .
