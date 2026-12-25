"""Намерение пациента до поиска по каталогу."""

import re

_RULES = (
    ("cancel", r"отмен(?:ить|и|ите|яйте|яю|а|у|ять)|откажусь|отказываюсь|отписаться"),
    (
        "reschedule",
        r"перен(?:ести|еси|есите|ос|оса|осить|осите)|перезапис(?:аться|ать)|перезапишите",
    ),
    ("book", r"запис(?:ать|аться|ывайте|ывай|ываюсь|ь)|запиши(?:те)?"),
)


def declines_booking(text: str) -> bool:
    return bool(re.search(r"\bне\s+(?:надо\s+|хочу\s+)?(?:запис|запиш)", text.casefold()))


def declines_change(text: str) -> bool:
    return bool(re.search(r"\bне\s+(?:надо\s+|хочу\s+)?(?:перен|отмен)", text.casefold()))


def detect(text: str) -> str | None:
    text = text.casefold().replace("ё", "е")
    if declines_booking(text) or declines_change(text):
        return None
    for action, pattern in _RULES:
        if re.search(rf"\b(?:{pattern})\b", text):
            return action
    return None
