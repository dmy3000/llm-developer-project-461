"""Оркестрация голосового хода и история разговоров в памяти процесса."""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import date
from uuid import uuid4

from voice import actions, clinic, llm, slots, tts
from voice.asr.base import Recognizer
from voice.catalog import Catalog
from voice.dates import MONTHS

ACK = "Сейчас проверю расписание."
logger = logging.getLogger(__name__)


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

        self.ack = tts.render(ACK)


class Assistant:
    def __init__(
        self,
        recognizer: Recognizer,
        facts: dict[str, str],
        templates: Templates,
        doctors: list[dict[str, str]],
    ) -> None:
        self.recognizer = recognizer
        self.facts = facts
        self.templates = templates
        self.doctors = doctors
        self.today = date.fromisoformat(facts["today"])
        self.tasks: set[asyncio.Task[None]] = set()
        self.background_audio: dict[str, bytes] = {}
        self.sessions: dict[str, Session] = {}
        self.turns: dict[str, Turn] = {}
        self._asr_lock = asyncio.Lock()

    async def close(self) -> None:
        tasks = list(self.tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _offer(self, session_id: str, turn_id: str, request: slots.Slots) -> None:
        start = time.perf_counter()
        day = request.day
        message = {"kind": "background", "session_id": session_id, "turn_id": turn_id}
        try:
            doctor = next(d for d in self.doctors if d["id"] == request.doctor_id)
            free = await clinic.get_slots(doctor["id"], day)
            at = slots.nearest(free, request.at)
            if at is None:
                text = "На этот день свободного времени нет. Назовите другой день."
            else:
                text = (
                    f"{doctor['name']}, {day.day} {MONTHS[day.month - 1]} в {at:%H:%M}. "
                    "Записать вас? Скажите «да, записывайте» или «нет»."
                )
        except Exception:
            logger.exception("Ошибка проверки расписания для хода %s", turn_id)
            message["error"] = "schedule"
            text = "Не удалось проверить расписание. Попробуйте ещё раз позже."

        lookup_ms = elapsed_ms(start)
        synthesis = time.perf_counter()
        try:
            spoken, audio = await asyncio.to_thread(tts.render, text)
        except Exception:
            logger.exception("Ошибка озвучки предложения для хода %s", turn_id)
            message["audio_error"] = True
        else:
            name = f"{turn_id}-offer"
            self.background_audio[name] = audio
            message.update(audio_url=f"/audio/{name}.wav", tts_text=spoken)
        message.update(
            text=text,
            at=time.time(),
            latency_ms={"slots": lookup_ms, "tts": elapsed_ms(synthesis)},
        )
        self.sessions[session_id].messages.append(message)

    async def _reply(self, journal: Journal, start: float) -> bytes:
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
            route = time.perf_counter()
            booking = None
            if actions.detect(transcript) == "book":
                parsed = slots.parse(transcript, self.doctors, self.today)
                if parsed.valid and parsed.doctor_id and parsed.day:
                    booking = parsed
            if booking:
                journal.source = "action"
                journal.text = ACK
                journal.tts_text, audio = self.templates.ack
                journal.latency_ms.update(route=elapsed_ms(route), llm=0.0, tts=0.0)
            else:
                audio = await self._reply(journal, route)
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
            if booking:
                task = asyncio.create_task(self._offer(session_id, turn_id, booking))
                self.tasks.add(task)
                task.add_done_callback(self.tasks.discard)
            return reply
