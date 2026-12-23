"""Провайдер для автопроверки: расшифровка заранее записана и ищется по хешу файла.

Автопроверка не ставит модель распознавания, поэтому подставляет этот провайдер
через ASR_PROVIDER=fixture. Файл ASR_FIXTURES хранит словарь «sha256 WAV → текст».
"""

import hashlib
import json
from pathlib import Path


class FixtureRecognizer:
    def __init__(self, path: str) -> None:
        self.transcripts = json.loads(Path(path).read_text(encoding="utf-8"))

    def transcribe(self, wav: bytes) -> str:
        digest = hashlib.sha256(wav).hexdigest()
        if digest not in self.transcripts:
            raise KeyError(f"Нет расшифровки для файла {digest[:12]}")
        return self.transcripts[digest]
