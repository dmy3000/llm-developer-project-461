import sys
import wave
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from voice import config, tts


@pytest.fixture
def loader(monkeypatch):
    load = Mock()
    monkeypatch.setitem(
        sys.modules, "piper_tts", SimpleNamespace(PiperVoice=SimpleNamespace(load=load))
    )
    monkeypatch.setattr(config, "PIPER_VOICE", "test-voice.onnx")
    tts._voice.cache_clear()
    yield load
    tts._voice.cache_clear()


def test_single_load_and_independent_wavs(loader):
    def write(text, wav):
        wav.setparams((1, 2, 22050, 0, "NONE", ""))
        wav.writeframes(text.encode("utf-16-le"))

    voice = loader.return_value
    voice.synthesize_wav.side_effect = write
    for text, expected in [
        ("<think>скрыто</think>**21 ₽**", "двадцать один рубль"),
        ("5 декабря", "пятого декабря"),
    ]:
        data = tts.synthesize(text)
        assert isinstance(data, bytes)
        with wave.open(BytesIO(data), "rb") as wav:
            assert wav.readframes(wav.getnframes()).decode("utf-16-le") == expected
    loader.assert_called_once_with("test-voice.onnx")


def test_empty_text_does_not_load_voice(loader):
    with pytest.raises(ValueError, match="Нет текста"):
        tts.synthesize("<think>закрытый текст")
    loader.assert_not_called()


def test_failed_load_is_not_cached(loader):
    loader.side_effect = FileNotFoundError
    for _ in range(2):
        with pytest.raises(FileNotFoundError):
            tts.synthesize("Здравствуйте")
    assert loader.call_args_list == [call("test-voice.onnx")] * 2


@pytest.mark.parametrize("fail", [False, True])
def test_synthesis_error_or_no_frames(loader, fail):
    def write(text, wav):
        wav.setparams((1, 2, 22050, 0, "NONE", ""))
        if fail:
            wav.writeframes(b"\x01\x00")
            raise RuntimeError("Ошибка синтеза")

    loader.return_value.synthesize_wav.side_effect = write
    with pytest.raises(RuntimeError if fail else ValueError):
        tts.synthesize("Ответ")
