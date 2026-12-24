"""Оркестрация голосового хода и история разговоров в памяти процесса."""

import asyncio
import time
from dataclasses import dataclass, field
from uuid import uuid4

from voice import llm, tts
from voice.asr.base import Recognizer
from voice.catalog import Catalog


class InvalidAudio(ValueError):
    """Реплику нельзя распознать."""


class TurnError(Exception):
    """Ход не завершён из-за ошибки одного из этапов."""


@dataclass
class Session:
    messages: list[dict] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass
class Journal:
    transcript: str
    source: str = ""
    score: float | None = None
    text: str = ""
    tts_text: str = ""
    llm_calls: int = 0
    llm_tokens: int = 0
    tts_calls: int = 0
    latency_ms: dict[str, float] = field(default_factory=dict)


@dataclass
class Turn:
    journal: Journal
    audio: bytes


def elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000


class Templates:
    """Каталог и его озвучка на время работы ассистента."""

    def __init__(self) -> None:
        self.catalog = Catalog()
        self.audio: dict[str, tuple[str, bytes]] = {}
        for item in self.catalog.items.values():
            try:
                self.audio[item.id] = tts.render(item.answer)
            except Exception as error:
                raise RuntimeError(f"Не удалось озвучить заготовку {item.id}") from error


class Assistant:
    def __init__(
        self, recognizer: Recognizer, facts: dict[str, str], templates: Templates
    ) -> None:
        self.recognizer = recognizer
        self.facts = facts
        self.templates = templates
        self.sessions: dict[str, Session] = {}
        self.turns: dict[str, Turn] = {}
        self._asr_lock = asyncio.Lock()

    async def _reply(self, journal: Journal) -> bytes:
        start = time.perf_counter()
        try:
            match = await asyncio.to_thread(self.templates.catalog.match, journal.transcript)
        except Exception as error:
            raise TurnError("Не удалось выполнить поиск по каталогу") from error
        journal.latency_ms["route"] = elapsed_ms(start)
        journal.score = match.score
        if match.item is not None:
            journal.source = "template"
            journal.text = match.item.answer
            journal.tts_text, audio = self.templates.audio[match.item.id]
            journal.latency_ms.update(llm=0.0, tts=0.0)
            return audio

        journal.source = "generated"
        start = time.perf_counter()
        journal.llm_calls += 1
        try:
            journal.text, journal.llm_tokens = await llm.answer(journal.transcript, self.facts)
        except Exception as error:
            raise TurnError("Не удалось получить ответ модели") from error
        journal.latency_ms["llm"] = elapsed_ms(start)

        start = time.perf_counter()
        journal.tts_calls += 1
        try:
            journal.tts_text, audio = await asyncio.to_thread(tts.render, journal.text)
        except Exception as error:
            raise TurnError("Не удалось озвучить ответ") from error
        journal.latency_ms["tts"] = elapsed_ms(start)
        return audio

    async def turn(self, session_id: str, wav: bytes) -> dict:
        start = time.perf_counter()
        session = self.sessions.setdefault(session_id, Session())
        async with session.lock:
            asr_start = time.perf_counter()
            async with self._asr_lock:
                try:
                    transcript = await asyncio.to_thread(self.recognizer.transcribe, wav)
                except KeyError as error:
                    raise InvalidAudio("Нет расшифровки записи") from error
                except Exception as error:
                    raise TurnError("Ошибка распознавания речи") from error
            if not transcript.strip():
                raise InvalidAudio("В записи не распознана речь")
            journal = Journal(transcript=transcript)
            journal.latency_ms["asr"] = elapsed_ms(asr_start)
            audio = await self._reply(journal)
            turn_id = uuid4().hex
            reply = {
                "turn_id": turn_id,
                "session_id": session_id,
                "source": journal.source,
                "text": journal.text,
                "audio_url": f"/audio/{turn_id}.wav",
            }
            journal.latency_ms["total"] = elapsed_ms(start)
            # Публикуем результат целиком, без переключения между корутинами.
            self.turns[turn_id] = Turn(journal, audio)
            session.messages.append({**reply, "kind": "reply", "at": time.time()})
            return reply
