"""Намерение пациента до поиска по каталогу."""

import re

_RULES = (
    ("cancel", r"отмен(?:ить|и|ите|яю|а|у|ять)|откажусь|отказываюсь|отписаться"),
    ("reschedule", r"перен(?:ести|еси|есите|ос|оса|осить)|перезапис(?:аться|ать)|перезапишите"),
    ("book", r"запис(?:ать|аться|ывайте|ывай|ываюсь|ь)|запиши(?:те)?"),
)


def detect(text: str) -> str | None:
    text = text.casefold().replace("ё", "е")
    if re.search(r"\bне\s+(?:надо\s+|хочу\s+)?(?:запис|запиш|перен|отмен)", text):
        return None
    for action, pattern in _RULES:
        if re.search(rf"\b(?:{pattern})\b", text):
            return action
    return None
