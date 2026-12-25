"""Сбор данных для записи. Выбор врача по правилам учебной клиники."""

import re
from dataclasses import dataclass, replace
from datetime import date, time
from typing import Literal

from voice.slots import Slots

ACK = "Сейчас проверю расписание."
FIND = "Сейчас найду вашу запись."
ASK_MOVE = "На какой день перенести приём?"
ASK_DOCTOR = "Что вас беспокоит? Я подберу врача и время."
ASK_DATE = "На какой день вас записать?"
ASK_TIME = "Уточните, пожалуйста, время приёма."
BAD_DATE = "Не удалось разобрать дату. Назовите день и месяц."
NO_WEEK = "На ближайшую неделю свободного времени нет. Назовите другой день."
NO_DAY = "На этот день свободного времени нет. Назовите другой день."

_PAIN = re.compile(r"\b(?:болит|болят|боль|больно|ноет)\b")
_NEGATED = re.compile(r"\b(?:не\s+(?:болит|болят|больно|ноет)|нет\s+боли|боли\s+нет)\b")
_COMPLAINTS = (
    ("хирург", r"\b(?:удалени|удалить|мудрост|опух\w*\s+щек|щек\w*\s+опух)"),
    ("ортодонт", r"\b(?:брекет|прикус)"),
    ("гигиенист", r"\b(?:чистк|налет)"),
    ("терапевт", r"\b(?:пломб|кариес)"),
)


def informational(text: str) -> bool:
    return bool(
        re.search(
            r"\b(?:сколько стоит|цена|стоимость|почем|во сколько обойдется|режим работы|"
            r"как подготовиться|подойдут ли|что делать)\b",
            text.casefold().replace("ё", "е"),
        )
    )


def complaint(text: str, *, doctor_selected: bool = False) -> tuple[str | None, bool | None]:
    text = text.casefold().replace("ё", "е")
    pain = None
    if _NEGATED.search(text):
        pain = False
        text = _NEGATED.sub("", text)
    if _PAIN.search(text):
        pain = True
    for specialty, pattern in _COMPLAINTS:
        if re.search(pattern, text):
            return specialty, pain
    # Боль ускоряет поиск, но сама по себе не меняет уже подобранного врача.
    return ("терапевт" if pain and not doctor_selected else None), pain


def list_doctors(doctors: list[dict]) -> str:
    names = ", ".join(f"{d['specialty']} {d['surname']}" for d in doctors)
    return f"У нас принимают {names}. К кому вас записать?"


def announce(specialty: str, prompt: str) -> str:
    return f"С этим поможет {specialty}. {prompt}" if specialty else prompt


def prompts(doctors: list[dict]) -> tuple[str, ...]:
    specialties = dict.fromkeys(["", *(d["specialty"] for d in doctors)])
    return (
        FIND,
        ASK_MOVE,
        ASK_DOCTOR,
        list_doctors(doctors),
        *(
            announce(s, prompt)
            for s in specialties
            for prompt in (ACK, ASK_DATE, BAD_DATE, ASK_TIME)
        ),
    )


@dataclass(frozen=True)
class Draft:
    doctor_id: str | None = None
    day: date | None = None
    at: time | None = None
    inferred: str = ""
    pain: bool = False
    asked_doctor: bool = False
    invalid_day: bool = False
    invalid_time: bool = False
    require_day: bool = False
    kind: Literal["book", "cancel", "reschedule"] = "book"
    appointment_id: str | None = None

    def update(
        self, fields: Slots, specialty: str | None, pain: bool | None, doctors: list[dict]
    ) -> Draft:
        doctor_id, inferred = self.doctor_id, self.inferred
        if fields.doctor_id or fields.ambiguous_doctor:
            doctor_id, inferred = fields.doctor_id, ""
        elif specialty and (not doctor_id or inferred):
            matches = [d for d in doctors if d["specialty"] == specialty]
            doctor_id = matches[0]["id"] if len(matches) == 1 else None
            inferred = specialty if doctor_id else ""
        return replace(
            self,
            doctor_id=doctor_id,
            asked_doctor=self.asked_doctor or fields.ambiguous_doctor,
            inferred=inferred,
            pain=self.pain if pain is None else pain,
            day=fields.day if fields.day or fields.invalid_day else self.day,
            at=fields.at if fields.at or fields.invalid_time else self.at,
            invalid_day=fields.invalid_day or (self.invalid_day and fields.day is None),
            invalid_time=fields.invalid_time or (self.invalid_time and fields.at is None),
            require_day=self.require_day and fields.day is None,
        )

    def question(self, doctors: list[dict]) -> str | None:
        if self.kind == "cancel":
            return None
        if self.kind == "book" and not self.doctor_id:
            return list_doctors(doctors) if self.asked_doctor else ASK_DOCTOR
        if self.invalid_day:
            return BAD_DATE
        if self.invalid_time:
            return ASK_TIME
        if self.kind == "reschedule" and not self.day:
            return ASK_MOVE
        if not self.day and (self.require_day or not self.pain):
            return ASK_DATE
        return None
