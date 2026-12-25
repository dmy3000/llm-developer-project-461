"""Оркестрация голосового хода и история разговоров в памяти процесса."""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from uuid import uuid4

from voice import actions, clinic, confirmation, llm, slots, tts
from voice.asr.base import Recognizer
from voice.catalog import Catalog
from voice.confirmation import Pending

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
    search_id: str | None = None
    pending: Pending | None = None

    def decide(self, text: str, visible: Pending | None) -> tuple[str, str, Pending | None] | None:
        choice = confirmation.decision(text, visible is not None)
        if choice is None:
            return None
        if visible is None or visible is not self.pending:
            if choice == "no":
                self.search_id = None
            return "clarify", confirmation.EMPTY, None
        if visible.phase == "running":
            return "action", confirmation.BUSY, None
        if visible.phase == "uncertain":
            if choice == "yes":
                return "action", confirmation.CHECK, visible
            return "clarify", confirmation.UNKNOWN, None
        if choice == "no":
            self.pending = None
            return "action", confirmation.DECLINE, None
        if choice == "yes":
            return "action", confirmation.CONFIRM, visible
        return "clarify", confirmation.ASK, None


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

        self.fixed = {text: tts.render(text) for text in (ACK, *confirmation.FIXED)}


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
        session = self.sessions[session_id]
        pending = None
        error = None
        try:
            doctor = next(d for d in self.doctors if d["id"] == request.doctor_id)
            free = await clinic.get_slots(doctor["id"], request.day)
            at = slots.nearest(free, request.at)
            if at is None:
                text = "На этот день свободного времени нет. Назовите другой день."
            else:
                pending = Pending(
                    doctor["id"], doctor["name"], datetime.combine(request.day, at), turn_id
                )
                text = f"{pending.label} Записать вас? Скажите «да, записывайте» или «нет»."
        except Exception:
            logger.exception("Ошибка проверки расписания для хода %s", turn_id)
            error = "schedule"
            text = "Не удалось проверить расписание. Попробуйте ещё раз позже."

        if session.search_id != turn_id:
            return
        message, audio = await self._background(session_id, turn_id, text, error, "slots", start)
        async with session.lock:
            if session.search_id != turn_id:
                return
            session.search_id = None
            session.pending = pending if audio and not error else None
            self._publish(session, message, audio, "offer")

    async def _book(
        self, session_id: str, turn_id: str, pending: Pending, check_only: bool
    ) -> None:
        start = time.perf_counter()
        session = self.sessions[session_id]
        text, error = await confirmation.execute(session_id, pending, check_only=check_only)
        message, audio = await self._background(session_id, turn_id, text, error, "booking", start)
        async with session.lock:
            if session.pending is not pending:
                return
            if error == "uncertain":
                pending.phase = "uncertain"
            else:
                session.pending = None
            self._publish(session, message, audio, "result")

    async def _background(
        self, session_id: str, turn_id: str, text: str, error: str | None, stage: str, start: float
    ) -> tuple[dict, bytes | None]:
        message = {"kind": "background", "session_id": session_id, "turn_id": turn_id, "text": text}
        if error:
            message["error"] = error
        latency = {stage: elapsed_ms(start)}
        synthesis = time.perf_counter()
        audio = None
        try:
            message["tts_text"], audio = await asyncio.to_thread(tts.render, text)
        except Exception:
            logger.exception("Ошибка озвучки сообщения для хода %s", turn_id)
            message["audio_error"] = True
        latency["tts"] = elapsed_ms(synthesis)
        message["latency_ms"] = latency
        return message, audio

    def _publish(self, session: Session, message: dict, audio: bytes | None, suffix: str) -> None:
        if audio:
            name = f"{message['turn_id']}-{suffix}"
            self.background_audio[name] = audio
            message["audio_url"] = f"/audio/{name}.wav"
        session.messages.append({**message, "at": time.time()})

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
        # Реплика, поступившая до предложения, не может подтвердить его после ASR.
        visible = session.pending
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
            turn_id = uuid4().hex
            work = None
            decision = session.decide(transcript, visible)
            if decision:
                journal.source, journal.text, pending = decision
                if pending:
                    check_only = pending.phase == "uncertain"
                    pending.phase = "running"
                    work = self._book(session_id, turn_id, pending, check_only)
            elif actions.detect(transcript) == "book":
                pending = session.pending
                if pending and pending.phase != "ready":
                    journal.source = "clarify"
                    journal.text = (
                        confirmation.BUSY if pending.phase == "running" else confirmation.UNKNOWN
                    )
                else:
                    session.pending = None
                    session.search_id = None
                    parsed = slots.parse(transcript, self.doctors, self.today)
                    if parsed.valid and parsed.doctor_id and parsed.day:
                        session.search_id = turn_id
                        journal.source = "action"
                        journal.text = ACK
                        work = self._offer(session_id, turn_id, parsed)
            if journal.source:
                journal.tts_text, audio = self.templates.fixed[journal.text]
                journal.latency_ms.update(route=elapsed_ms(route), llm=0.0, tts=0.0)
            else:
                audio = await self._reply(journal, route)
            reply = {
                "turn_id": turn_id,
                "session_id": session_id,
                "source": journal.source,
                "background_expected": work is not None,
                "text": journal.text,
                "audio_url": f"/audio/{turn_id}.wav",
            }
            journal.latency_ms["total"] = elapsed_ms(start)
            # Публикуем результат целиком, без переключения между корутинами.
            self.turns[turn_id] = Turn(journal, audio)
            session.messages.append({**reply, "kind": "reply", "at": time.time()})
            if work is not None:
                task = asyncio.create_task(work)
                self.tasks.add(task)
                task.add_done_callback(self.tasks.discard)
            return reply
