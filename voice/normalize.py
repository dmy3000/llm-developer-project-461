"""Подготовка ответа стоматологии к чтению вслух."""

import re
from datetime import date

from num2words import num2words

_MONTHS = (
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
)
_YEAR_SUFFIX = r"(?:\s+г(?:ода\b|(?=\.)))?"
_DATE = re.compile(
    r"(?<![\d.])(?:"
    r"(?P<day>\d{1,2})\s+(?P<month>" + "|".join(_MONTHS) + r")\b"
    r"(?:\s+(?P<year>\d{4})\b" + _YEAR_SUFFIX + r")?"
    r"|(?P<dd>\d{2})\.(?P<mm>0[1-9]|1[0-2])"
    r"(?:\.(?P<yyyy>\d{4})" + _YEAR_SUFFIX + r"|(?!\s*(?:%|₽|руб)))"
    r")(?!\d|\.\d)",
    re.I,
)
_TIME = re.compile(r"(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?!\d)")
_NUMBER = re.compile(
    r"(?P<number>\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?!\d)|\d+)"
    r"(?:[.,](?P<decimal>\d+))?"
    r"(?:\s*(?P<unit>₽|руб(?:ль|ля|лей)?\b|%))?",
    re.I,
)


def _form(n: int, one: str, few: str, many: str) -> str:
    if 11 <= n % 100 <= 14:
        return many
    if n % 10 == 1:
        return one
    return few if 2 <= n % 10 <= 4 else many


def _after(match: re.Match, prepositions: str) -> bool:
    return bool(re.search(rf"\b(?:{prepositions})\s+$", match.string[: match.start()], re.I))


def _date(match: re.Match) -> str:
    day = int(match["day"] or match["dd"])
    month = match["month"].lower() if match["month"] else _MONTHS[int(match["mm"]) - 1]
    year = match["year"] or match["yyyy"]
    # Без года допускаем 29 февраля.
    date(int(year or 2000), _MONTHS.index(month) + 1, day)
    case = "nominative" if _after(match, "на|по") else "genitive"
    words = num2words(day, lang="ru", to="ordinal", gender="n", case=case)
    result = f"{words} {month}"
    if year:
        ordinal = num2words(int(year), lang="ru", to="ordinal", case="genitive")
        result += f" {ordinal} года"
    return result


def _time(match: re.Match) -> str:
    hour, minute = map(int, match.groups())
    genitive = _after(match, "с|до|после|от")
    case = "genitive" if genitive else "nominative"
    hours = num2words(hour, lang="ru", case=case)
    if minute:
        leading = "ноль " if minute < 10 else ""
        return f"{hours} {leading}{num2words(minute, lang='ru', case=case)}"
    if re.match(r"\s+до\s+\d{1,2}:", match.string[match.end() :], re.I):
        return hours
    noun = (
        _form(hour, "часа", "часов", "часов") if genitive else _form(hour, "час", "часа", "часов")
    )
    return f"{hours} {noun}"


def _hours(match: re.Match) -> str:
    # Мок клиники передаёт часы работы без минут.
    prefix, start, end = match.groups()
    first = num2words(int(start), lang="ru", case="genitive")
    last = num2words(int(end), lang="ru", case="genitive")
    return f"{prefix} {first} до {last}"


def _fraction(match: re.Match) -> str:
    top, bottom = map(int, match.groups())
    if not bottom:
        raise ValueError("Нулевой знаменатель дроби")
    single = top % 10 == 1 and top % 100 != 11
    denominator = num2words(
        bottom,
        lang="ru",
        to="ordinal",
        gender="f",
        case="nominative" if single else "genitive",
        plural=not single,
    )
    return f"{num2words(top, lang='ru', gender='f')} {denominator}"


def _number(match: re.Match) -> str:
    n = int("".join(match["number"].split()))
    decimal, unit = match["decimal"], match["unit"]
    tail = match.string[match.end() :]
    genitive = _after(match, "от|до|около|после") and bool(unit)
    if decimal:
        if (
            not unit
            and n == 1
            and decimal.rstrip("0") == "5"
            and re.match(r"\s+часа\b", tail, re.I)
        ):
            return "полтора"
        words = num2words(f"{n}.{decimal}", lang="ru")
    elif not unit and re.match(r"\s+минут[аыу]?\b", tail, re.I):
        case = "accusative" if re.match(r"\s+минуту\b", tail, re.I) else "nominative"
        return num2words(n, lang="ru", gender="f", case=case)
    else:
        words = num2words(n, lang="ru", case="genitive" if genitive else "nominative")
    if not unit:
        return words
    forms = ("процент", "процента", "процентов") if unit == "%" else ("рубль", "рубля", "рублей")
    one, few, many = forms
    if decimal:
        noun = few
    elif genitive:
        noun = _form(n, few, many, many)
    else:
        noun = _form(n, one, few, many)
    return f"{words} {noun}"


def _visible_text(text: str) -> str:
    """Скрываем также вложенные блоки и оборванный конец ответа."""
    parts = []
    start = depth = 0
    for tag in re.finditer(r"<(/?)think\b[^>]*>", text, re.I):
        if depth == 0:
            parts.append(text[start : tag.start()])
        if tag[1]:
            depth = max(0, depth - 1)
        elif not tag[0].endswith("/>"):
            depth += 1
        start = tag.end()
    if depth == 0:
        parts.append(text[start:])
    return " ".join(parts)


def display_text(text: str) -> str:
    """Видимая часть ответа, с исходными числами и без разметки."""
    text = _visible_text(text)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"</?[a-z][^>]*>", "", text, flags=re.I)
    text = re.sub(r"(?m)^[ \t]*(?:#{1,6}|[-+*>])\s+", "", text)
    text = re.sub(r"[*_\x60~]+", "", text)
    return " ".join(text.split())


def normalize(text: str) -> str:
    """Сначала разбираем составные выражения, затем оставшиеся числа."""
    text = _DATE.sub(_date, display_text(text))
    text = re.sub(r"\b([сС]) (\d{1,2}) до (\d{1,2})\b(?!:|[.,]\d)", _hours, text)
    text = _TIME.sub(_time, text)
    text = re.sub(r"\b(\d+)/(\d+)\b", _fraction, text)
    text = _NUMBER.sub(_number, text)
    return " ".join(text.split())
