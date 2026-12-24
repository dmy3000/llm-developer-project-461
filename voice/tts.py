"""Локальная озвучка ответов голосом Piper."""

import wave
from functools import cache
from io import BytesIO
from threading import Lock

from voice import config
from voice.normalize import normalize

_lock = Lock()


@cache
def _voice():
    from piper_tts import PiperVoice

    return PiperVoice.load(config.PIPER_VOICE)


def synthesize(text: str) -> bytes:
    """Возвращает самостоятельную запись WAV с произнесённым ответом."""
    spoken = normalize(text)
    if not spoken:
        raise ValueError("Нет текста для озвучивания")

    buffer = BytesIO()
    # Не допускаем параллельной первой загрузки и обращения к одному голосу.
    with _lock:
        voice = _voice()
        with wave.open(buffer, "wb") as wav:
            voice.synthesize_wav(spoken, wav)
            if not wav.getnframes():
                raise ValueError("Piper не вернул звуковые кадры")
    return buffer.getvalue()
