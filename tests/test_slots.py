from datetime import date, time

import pytest

from stand.server import DOCTORS
from voice.slots import Slots, nearest, parse

TODAY = date(2026, 12, 1)


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "Запишите меня к доктору Смирновой на 5 декабря в 14:30.",
            Slots("smirnova", date(2026, 12, 5), time(14, 30)),
        ),
        ("К хирургу Иванову на 7 декабря в 10 утра", Slots("ivanov", date(2026, 12, 7), time(10))),
        ("К Смирновой на 6 декабря", Slots("smirnova", date(2026, 12, 6), None)),
        ("У Иванова завтра в 3 часа дня", Slots("ivanov", date(2026, 12, 2), time(15))),
        ("К ортодонту послезавтра", Slots("kuznetsov", date(2026, 12, 3), None)),
        ("К Орловой в понедельник", Slots("orlova", date(2026, 12, 7), None)),
        ("К терапевту в среду", Slots("smirnova", date(2026, 12, 2), None)),
        ("К гигиенисту 23 января", Slots("orlova", date(2027, 1, 23), None)),
        ("К Кузнецову 30 ноября", Slots("kuznetsov", date(2027, 11, 30), None)),
        ("Сегодня в 09:00", Slots(None, TODAY, time(9))),
        ("На 1 декабря", Slots(None, TODAY, None)),
        ("Хочу записаться на приём.", Slots(None, None, None)),
        ("К хирургу Смирновой", Slots(None, None, None, ambiguous_doctor=True)),
        ("Иванову или Кузнецову", Slots(None, None, None, ambiguous_doctor=True)),
    ],
)
def test_parse(text, expected):
    assert parse(text, DOCTORS, TODAY) == expected


@pytest.mark.parametrize("text", ["32 декабря", "31 апреля", "завтра в 25:00", "завтра в 9:72"])
def test_invalid(text):
    assert not parse(text, DOCTORS, TODAY).valid


def test_nearest():
    free = [time(10, 30), time(9, 30), time(9)]
    assert nearest([], time(14)) is None
    assert nearest(free, None) == time(9)
    assert nearest(free, time(10, 30)) == time(10, 30)
    assert nearest(free, time(10)) == time(9, 30)
    assert nearest(free, time(10, 1)) == time(10, 30)


@pytest.mark.parametrize(
    "text", ["на 32 декабря", "на декабрь", "в декабре", "число", "на какое число"]
)
def test_invalid_day_does_not_hide_time(text):
    fields = parse(f"к Иванову {text} в 11:15", DOCTORS, TODAY)
    assert fields.invalid_day and fields.day is None
    assert fields.doctor_id == "ivanov" and fields.at == time(11, 15)


def test_invalid_time_does_not_hide_day():
    fields = parse("к Иванову завтра в 29:70", DOCTORS, TODAY)
    assert fields.invalid_time and fields.at is None
    assert fields.doctor_id == "ivanov" and fields.day == date(2026, 12, 2)
