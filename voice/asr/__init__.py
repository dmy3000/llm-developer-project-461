from voice import config
from voice.asr.base import Recognizer


def make_recognizer() -> Recognizer:
    if config.ASR_PROVIDER == "fixture":
        from voice.asr.fixture import FixtureRecognizer

        return FixtureRecognizer(config.ASR_FIXTURES)
    if config.ASR_PROVIDER == "gigaam":
        from voice.asr.gigaam import GigaAMRecognizer

        return GigaAMRecognizer(config.GIGAAM_MODEL)
    raise ValueError(f"Неизвестный ASR_PROVIDER: {config.ASR_PROVIDER}")
