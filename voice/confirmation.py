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
FIXED = (CONFIRM, DECLINE, EMPTY, ASK, BUSY, CHECK, UNKNOWN)


@dataclass
class Pending:
    doctor_id: str
    doctor_name: str
    start: datetime
    offer_turn_id: str
    kind: Literal["book"] = field(default="book", init=False)
    idempotency_key: str = field(default_factory=lambda: uuid4().hex)
    phase: Literal["ready", "running", "uncertain"] = "ready"

    @property
    def label(self) -> str:
        at = self.start
        return f"{self.doctor_name}, {at.day} {MONTHS[at.month - 1]} в {at:%H:%M}."


def decision(text: str, offered: bool) -> Literal["yes", "no", "unclear"] | None:
    words = re.findall(r"\w+", text.casefold())
    if words and words[0] == "нет":
        return "no"
    if words and words[0] == "да":
        if any(
            w
            in {
                "нет",
                "не",
                "но",
                "только",
                "лучше",
                "завтра",
                "послезавтра",
                "позже",
                "раньше",
                "погодите",
                "стоп",
            }
            or w.startswith(("отмен", "перен", "вместо", "откаж", "передум", "друг", "подожд"))
            or w.isdigit()
            for w in words[1:]
        ):
            return "unclear"
        return "yes"
    if offered and len(words) <= 2:
        return "unclear"
    return None


async def execute(session_id: str, pending: Pending, *, check_only: bool) -> tuple[str, str | None]:
    """После потери ответа сверяем точный слот. Пустой GET не доказывает отказ."""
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
