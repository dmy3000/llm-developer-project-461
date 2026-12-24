"""Локальное распознавание речи с пунктуацией и записью чисел цифрами."""

from tempfile import NamedTemporaryFile


class GigaAMRecognizer:
    def __init__(self, model_name: str) -> None:
        import gigaam

        self._model = gigaam.load_model(model_name, device="cpu")

    def transcribe(self, wav: bytes) -> str:
        with NamedTemporaryFile(suffix=".wav", delete_on_close=False) as audio:
            audio.write(wav)
            audio.close()
            result = self._model.transcribe(audio.name)
        text = result["e2e"].text
        if not isinstance(text, str):
            raise TypeError("GigaAM не вернула текст e2e")
        return text
