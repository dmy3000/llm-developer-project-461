"""Разбор просьбы пациента и выбор свободного времени без сетевых вызовов."""

import re
from dataclasses import dataclass
from datetime import date, time, timedelta

from voice.dates import MONTHS

_WEEKDAYS = (
    r"понедельник[ауе]?",
    r"вторник[ауе]?",
    r"сред[ауые]",
    r"четверг[ауе]?",
    r"пятниц[ауые]",
    r"суббот[ауые]",
    r"воскресень[еяю]",
)
_DATE = re.compile(r"\b(\d{1,2})(?:-?(?:го|е))?\s+(" + "|".join(MONTHS) + r")\b(?:\s+(\d{4})\b)?")
_INCOMPLETE_DAY = re.compile(
    r"\b(?:(?:январ|феврал|апрел|июн|июл|сентябр|октябр|ноябр|декабр)[ьяею]"
    r"|ма[йяею]|(?:март|август)[аеу]?|числ[оае]|на\s+\w+\s+недел[ею])\b"
)
_TIME = re.compile(
    r"\b(?:(в|на)\s+)?(\d{1,2})(?::(\d+))?\b"
    r"(?:\s+(час(?:а|ов)?))?(?:\s+(утра|дня|вечера|ночи))?\b"
)


@dataclass(frozen=True)
class Slots:
    doctor_id: str | None
    day: date | None
    at: time | None
    ambiguous_doctor: bool = False
    invalid_day: bool = False
    invalid_time: bool = False

    @property
    def valid(self) -> bool:
        return not (self.ambiguous_doctor or self.invalid_day or self.invalid_time)

    @property
    def mentioned(self) -> bool:
        return not self.valid or any((self.doctor_id, self.day, self.at))


def _doctor(text: str, doctors: list[dict[str, str]]) -> tuple[str | None, bool]:
    def mentions(word: str) -> bool:
        word = word.casefold().replace("ё", "е")
        if word.endswith("а"):
            pattern = re.escape(word[:-1]) + r"(?:а|ой|у|е|ы|ою)"
        else:
            pattern = re.escape(word) + r"(?:а|у|ом|ым|е)?"
        return bool(re.search(rf"\b{pattern}\b", text))

    names = {d["id"] for d in doctors if mentions(d["surname"])}
    specialties = {d["id"] for d in doctors if mentions(d["specialty"])}
    matches = names & specialties if names and specialties else names or specialties
    if len(matches) == 1:
        return next(iter(matches)), False
    # После «к» фамилия может не склоняться. При распознавании «к» иногда пропадает.
    unknown = re.search(
        r"\bк\s+(?:(?:врачу|доктору)\s+)?(?!(?:врачу|доктору|нему|ней|вам|нам)\b)"
        r"[а-я-]+\b|^(?:да[\s,.]+)?[а-я-]+(?:енко|швили|дзе|ян|[ое]в(?:у|ой))\b",
        text,
    )
    return None, bool(names or specialties or unknown)


def _day(text: str, today: date) -> date | None:
    if match := _DATE.search(text):
        day, month, year = match.groups()
        month_num = MONTHS.index(month) + 1
        if not year:
            year = today.year + ((month_num, int(day)) < (today.month, today.day))
        result = date(int(year), month_num, int(day))
        if result < today:
            raise ValueError("Прошедшая дата с явным годом")
        return result
    if _INCOMPLETE_DAY.search(text):
        raise ValueError("Не удалось разобрать дату")
    for offset, word in enumerate(("сегодня", "завтра", "послезавтра")):
        if re.search(rf"\b{word}\b", text):
            return today + timedelta(days=offset)
    for weekday, word in enumerate(_WEEKDAYS):
        if re.search(rf"\b{word}\b", text):
            return today + timedelta(days=(weekday - today.weekday()) % 7)
    return None


def _time(text: str) -> time | None:
    # Число месяца не должно становиться часом, даже после «на».
    text = _DATE.sub(" ", text)
    for match in _TIME.finditer(text):
        prefix, hour, minute, unit, period = match.groups()
        if not (minute or unit or period or prefix == "в"):
            continue
        if minute is not None and len(minute) != 2:
            raise ValueError("Ожидаются две цифры минут")
        value = int(hour)
        if period in ("дня", "вечера") and 1 <= value < 12:
            value += 12
        if period == "ночи" and value == 12:
            value = 0
        return time(value, int(minute or 0))
    if re.search(
        r"\b(?:утром|днем|вечером|ночью|в\s+\w+\s+(?:утра|дня|вечера|ночи|час\w*))\b", text
    ):
        raise ValueError("Нужно уточнить время")
    return None


def parse(text: str, doctors: list[dict[str, str]], today: date) -> Slots:
    text = text.casefold().replace("ё", "е")
    doctor_id, ambiguous = _doctor(text, doctors)
    invalid_day = invalid_time = False
    try:
        day = _day(text, today)
    except ValueError:
        day, invalid_day = None, True
    try:
        at = _time(text)
    except ValueError:
        at, invalid_time = None, True
    return Slots(doctor_id, day, at, ambiguous, invalid_day, invalid_time)


def nearest(free: list[time], at: time | None) -> time | None:
    if not free or at is None:
        return min(free, default=None)

    def distance(slot: time) -> tuple[int, time]:
        minutes = (slot.hour - at.hour) * 60 + slot.minute - at.minute
        return abs(minutes), slot

    return min(free, key=distance)
