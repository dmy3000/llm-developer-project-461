"""Общий вид провайдера распознавания: байты WAV на входе, текст на выходе."""

from typing import Protocol


class Recognizer(Protocol):
    def transcribe(self, wav: bytes) -> str: ...
