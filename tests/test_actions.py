import pytest

from voice.actions import detect


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Хочу отменить запись к Орловой", "cancel"),
        ("Отмените, пожалуйста, мою запись.", "cancel"),
        ("Перенесите мою запись на 10 декабря.", "reschedule"),
        ("Можно перенести мой приём у Иванова?", "reschedule"),
        ("Запишите меня на чистку в пятницу", "book"),
        ("Хочу записаться на приём", "book"),
        ("Запиши меня к Смирновой", "book"),
        ("Сколько стоит профессиональная чистка зубов?", None),
        ("Клиника работает в субботу?", None),
        ("У Кузнецова есть свободное время 15 января?", None),
        ("Как подготовиться к удалению зуба?", None),
        ("Да.", None),
    ],
)
def test_detect(text, expected):
    assert detect(text) == expected
