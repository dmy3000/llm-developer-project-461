"""Оркестрация голосового хода и история разговоров в памяти процесса."""

import asyncio
import logging
import time
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from uuid import uuid4

from voice import actions, booking, clinic, confirmation, llm, slots, tts
from voice.asr.base import Recognizer
from voice.booking import Draft
from voice.catalog import Catalog
from voice.confirmation import Pending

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
    draft: Draft | None = None

    def route(
        self, text: str, visible: Pending | None, doctors: list[dict], today: date
    ) -> tuple[str, str, Pending | Draft | None] | None:
        choice = confirmation.decision(text, visible is not None)
        intent = actions.detect(text)
        if self.pending and self.pending.phase != "ready":
            if choice or intent == "book":
                if self.pending.phase == "running":
                    return "action", confirmation.BUSY, None
                if choice == "yes" and visible is self.pending:
                    return "action", confirmation.CHECK, visible
                return "clarify", confirmation.UNKNOWN, None
            return None

        active = self.draft is not None or self.pending is not None
        if active and (actions.declines_booking(text) or intent in ("cancel", "reschedule")):
            self.pending = self.draft = self.search_id = None
            return "action", confirmation.DECLINE, None
        if choice == "no":
            self.search_id = self.draft = None
            if visible is not None and visible is self.pending:
                self.pending = None
                return "action", confirmation.DECLINE, None
            return "clarify", confirmation.EMPTY, None

        if not active and intent != "book" and not choice:
            return None
        if booking.informational(text):
            return None

        fields = slots.parse(text, doctors, today)
        # Изменение условий важнее начального «да» и правила про короткий ответ.
        # «Да, запишите к ...» уточняет предложение, «Хочу записаться» начинает новое.
        new_request = intent == "book" and choice not in ("yes", "qualified")
        doctor_selected = self.pending is not None or bool(self.draft and self.draft.doctor_id)
        specialty, pain = (
            booking.complaint(text, doctor_selected=doctor_selected and not new_request)
            if active or intent == "book"
            else (None, None)
        )
        correction = fields.mentioned or specialty is not None or pain is not None
        if choice and not (active and correction) and not new_request:
            if visible is None or visible is not self.pending:
                return "clarify", confirmation.EMPTY, None
            if choice == "yes":
                return "action", confirmation.CONFIRM, visible
            return "clarify", confirmation.ASK, None

        if new_request:
            draft = Draft()
        elif self.pending and correction:
            previous = self.pending
            draft = Draft(
                None if specialty else previous.doctor_id,
                previous.start.date(),
                previous.start.time(),
            )
        elif self.draft and (not self.search_id or correction):
            draft = self.draft
        else:
            return None

        self.pending = self.search_id = None
        draft = draft.update(fields, specialty, pain, doctors)
        question = draft.question(doctors)
        if question:
            self.draft = replace(draft, asked_doctor=draft.doctor_id is None)
            return "clarify", booking.announce(draft.inferred, question), None
        self.draft = draft
        return "action", booking.announce(draft.inferred, booking.ACK), draft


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

    def __init__(self, doctors: list[dict]) -> None:
        self.catalog = Catalog()
        self.audio: dict[str, tuple[str, bytes]] = {}
        for item in self.catalog.items.values():
            try:
                self.audio[item.id] = tts.render(item.answer)
            except Exception as error:
                raise RuntimeError(f"Не удалось озвучить заготовку {item.id}") from error

        self.fixed = {
            text: tts.render(text) for text in (*booking.prompts(doctors), *confirmation.FIXED)
        }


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

    async def _offer(self, session_id: str, turn_id: str, request: Draft) -> None:
        start = time.perf_counter()
        session = self.sessions[session_id]
        pending = None
        error = None
        try:
            doctor = next(d for d in self.doctors if d["id"] == request.doctor_id)
            days = 1 if request.day else 7
            for offset in range(days):
                if session.search_id != turn_id:
                    return
                day = request.day or (self.today + timedelta(days=offset))
                free = await clinic.get_slots(doctor["id"], day)
                at = slots.nearest(free, request.at if request.day else None)
                if at is not None:
                    pending = Pending(
                        doctor["id"], doctor["name"], datetime.combine(day, at), turn_id
                    )
                    text = f"{pending.label} Записать вас? Скажите «да, записывайте» или «нет»."
                    break
            else:
                text = booking.NO_DAY if request.day else booking.NO_WEEK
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
            session.draft = None
            if session.pending is None:
                # Только явная дата возобновляет поиск после пустой недели или сбоя.
                session.draft = replace(request, day=None, require_day=True)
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
            decision = session.route(transcript, visible, self.doctors, self.today)
            if decision:
                journal.source, journal.text, action = decision
                if isinstance(action, Pending):
                    check_only = action.phase == "uncertain"
                    action.phase = "running"
                    work = self._book(session_id, turn_id, action, check_only)
                elif isinstance(action, Draft):
                    session.search_id = turn_id
                    work = self._offer(session_id, turn_id, action)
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
