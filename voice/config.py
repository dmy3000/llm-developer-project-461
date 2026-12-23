"""Настройки из переменных окружения. Значения по умолчанию подходят для локальной Ollama."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RUNTIME = ROOT / "runtime"

STAND_URL = os.environ.get("STAND_URL", "http://127.0.0.1:8100")
API_PORT = int(os.environ.get("API_PORT", "8000"))

ASR_PROVIDER = os.environ.get("ASR_PROVIDER", "gigaam")
ASR_FIXTURES = os.environ.get("ASR_FIXTURES", str(DATA / "asr" / "fixtures.json"))
GIGAAM_MODEL = os.environ.get("GIGAAM_MODEL", "v4_rnnt")

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:11434/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen3:1.7b")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "none")

EMBED_BASE_URL = os.environ.get("EMBED_BASE_URL", LLM_BASE_URL)
EMBED_MODEL = os.environ.get("EMBED_MODEL", "qwen3-embedding:0.6b")

PIPER_VOICE = os.environ.get("PIPER_VOICE", str(ROOT / "models" / "ru_RU-denis-medium.onnx"))

# Порог близости подбирает make threshold и пишет в data/threshold.txt.
# Переменная MATCH_THRESHOLD нужна, только чтобы временно попробовать другое значение.
THRESHOLD_FILE = DATA / "threshold.txt"
_saved = THRESHOLD_FILE.read_text().strip() if THRESHOLD_FILE.exists() else "0.75"
MATCH_THRESHOLD = float(os.environ.get("MATCH_THRESHOLD", _saved))
