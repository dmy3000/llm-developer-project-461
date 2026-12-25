"""Подтверждение конкретного предложения и сверка результата с клиникой."""

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal
from uuid import uuid4

import httpx

from voice import clinic
from voice.dates import MONTHS

logger = logging.getLogger(__name__)

CONFIRM = "Хорошо, оформляю."
DECLINE = "Хорошо, не записываю."
EMPTY = "Сейчас подтверждать нечего."
ASK = "Записать вас? Скажите «да» или «нет»."
BUSY = "Уже проверяю результат записи."
CHECK = "Проверю, появилась ли запись."
UNKNOWN = "Не удалось уточнить результат записи. Скажите «да», чтобы проверить её ещё раз."
KEEP = "Хорошо, оставляю запись без изменений."
ASK_CHANGE = "Подтвердите изменение. Скажите «да» или «нет»."
CHECK_CHANGE = "Проверю результат изменения записи."
FIXED = (CONFIRM, DECLINE, EMPTY, ASK, BUSY, CHECK, UNKNOWN, KEEP, ASK_CHANGE, CHECK_CHANGE)


@dataclass
class Pending:
    doctor_id: str
    doctor_name: str
    start: datetime
    offer_turn_id: str
    idempotency_key: str = field(default_factory=lambda: uuid4().hex)
    phase: Literal["ready", "running", "uncertain"] = "ready"
    kind: Literal["book", "cancel", "reschedule"] = "book"
    appointment_id: str | None = None
    original_start: str | None = None

    @property
    def label(self) -> str:
        at = self.start
        return f"{self.doctor_name}, {at.day} {MONTHS[at.month - 1]} в {at:%H:%M}."


# Проверяем согласие целиком: неизвестное продолжение может менять условия приёма.
_CONSENT = re.compile(
    r"да(?: пожалуйста)?(?: (?:записывайте|запишите|оформляйте|запиши)(?: меня)?"
    r"| подтверждаю(?: запись)?| согласен| согласна| да)?(?: пожалуйста| спасибо)?"
)


def decision(
    text: str, offered: bool, kind: str = "book"
) -> Literal["yes", "no", "qualified", "unclear"] | None:
    words = re.findall(r"\w+", text.casefold())
    if words and words[0] == "нет":
        return "no"
    if words and words[0] == "да":
        phrase = " ".join(words)
        specific = {
            "cancel": ("да отмените", "да отменяйте"),
            "reschedule": ("да перенесите", "да переносите"),
        }
        consent = _CONSENT.fullmatch(phrase) or phrase in specific.get(kind, ())
        return "yes" if "?" not in text and consent else "qualified"
    if offered and len(words) <= 2:
        return "unclear"
    return None


async def execute(session_id: str, pending: Pending, *, check_only: bool) -> tuple[str, str | None]:
    """После потери ответа сверяем точный слот. Пустой GET не доказывает отказ."""
    if pending.kind != "book":
        return await _change(session_id, pending, check_only)
    if not check_only:
        for attempt in range(2):
            try:
                await clinic.create_appointment(
                    session_id,
                    pending.doctor_id,
                    pending.start,
                    idempotency_key=pending.idempotency_key,
                )
                return f"Вы записаны. {pending.label}", None
            except httpx.HTTPStatusError as error:
                status = error.response.status_code
                if attempt == 0 and status == 409:
                    return "Это время уже занято. Пожалуйста, выберите другое время.", "busy"
                if attempt == 0 and 400 <= status < 500 and status != 408:
                    return "Клиника отклонила запись. Попробуйте позже.", "rejected"
                break
            except httpx.TransportError, TimeoutError:
                continue
            except Exception:
                logger.exception("Не удалось проверить ответ на запись")
                break

    try:
        records = await clinic.get_appointments(session_id)
        if any(
            row["patient"] == session_id
            and row["doctor_id"] == pending.doctor_id
            and row["start"] == pending.start.isoformat(timespec="minutes")
            for row in records
        ):
            return f"Ваша запись найдена. {pending.label}", None
    except Exception:
        logger.exception("Не удалось сверить запись")
    return UNKNOWN, "uncertain"


async def _change(session_id: str, pending: Pending, check_only: bool) -> tuple[str, str | None]:
    """После неопределённого результата разрешена только сверка того же приёма."""
    appointment_id = pending.appointment_id
    stale = ("Запись изменилась. Пожалуйста, повторите просьбу.", "stale")
    if not appointment_id or not pending.original_start:
        return stale
    cancel = pending.kind == "cancel"
    target = pending.start.isoformat(timespec="minutes")
    success = ("Запись отменена." if cancel else f"Запись перенесена. {pending.label}", None)

    async def current():
        rows = await clinic.get_appointments(session_id)
        return next((row for row in rows if row["id"] == appointment_id), None)

    if not check_only:
        try:
            row = await current()
        except Exception:
            logger.exception("Не удалось проверить исходную запись")
            return "Не удалось проверить запись. Повторите просьбу.", "schedule"
        if row is None:
            return success if cancel else stale
        if (row["patient"], row["doctor_id"], row["start"]) != (
            session_id,
            pending.doctor_id,
            pending.original_start,
        ):
            return stale

        try:
            if cancel:
                result = await clinic.cancel(appointment_id)
            else:
                result = await clinic.reschedule(appointment_id, pending.start)
            if (result["patient"], result["doctor_id"], result["start"]) == (
                session_id,
                pending.doctor_id,
                target,
            ):
                return success
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if status == 404:
                return success if cancel else stale
            if status == 409:
                return "Это время уже занято. Пожалуйста, выберите другое время.", "busy"
            if 400 <= status < 500 and status != 408:
                return "Клиника отклонила изменение записи.", "rejected"
        except httpx.TransportError, TimeoutError:
            pass
        except Exception:
            logger.exception("Не удалось проверить ответ на изменение записи")

    try:
        row = await current()
        if cancel and row is None:
            return success
        if (
            not cancel
            and row
            and (row["patient"], row["doctor_id"], row["start"])
            == (session_id, pending.doctor_id, target)
        ):
            return success
    except Exception:
        logger.exception("Не удалось сверить изменение записи")
    return UNKNOWN, "uncertain"
