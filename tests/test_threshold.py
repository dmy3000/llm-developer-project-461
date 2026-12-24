from math import nextafter
from unittest.mock import patch

import pytest

from scripts import tune_threshold
from scripts.tune_threshold import best_threshold
from voice import config
from voice.catalog import Item, Match

ITEM = Item("hours", "До вечера")


@pytest.mark.parametrize(
    ("labels", "midpoint", "accuracy"),
    [
        ([(None, 0.6), ("hours", 0.8)], 0.7, 1),
        # Неверный ID не даёт балла ни при каком пороге и не дробит интервал.
        ([(None, 0.6), ("other", 0.65), ("hours", 0.8)], 0.7, 2 / 3),
        # Совпадающие оценки нельзя разделить.
        ([(None, 0.5), ("hours", 0.5), ("hours", 0.5)], -0.25, 2 / 3),
        # Два раздельных максимума. Выбираем более широкий.
        ([(None, 0.1), ("hours", 0.4), (None, 0.8), ("hours", 0.9)], 0.25, 0.75),
        # При равной ширине выбираем более высокий порог.
        ([(None, 0), ("hours", 0.25), (None, 0.5), ("hours", 0.75)], 0.625, 0.75),
        ([(None, 0.8)], 0.9, 1),
        ([("hours", -1.0)], -1.0, 1),
        ([(None, 0.5), ("hours", nextafter(0.5, 1))], nextafter(0.5, 1), 1),
    ],
)
def test_best_threshold(labels, midpoint, accuracy):
    pairs = [(target, Match(ITEM, score)) for target, score in labels]
    threshold, fraction = best_threshold(pairs)
    assert threshold == pytest.approx(midpoint)
    assert fraction == accuracy
    hits = sum((ITEM.id if score >= threshold else None) == t for t, score in labels)
    assert hits / len(labels) == accuracy


@pytest.mark.parametrize(
    "pairs", [[], [(None, Match(None, 0.4))], [(None, Match(ITEM, float("nan")))]]
)
def test_invalid_measurement(pairs):
    with pytest.raises(ValueError):
        best_threshold(pairs)


def test_missing_side_and_zero_margin(capsys):
    tune_threshold.show_margins(["Вопрос"], [Match(ITEM, 0.7)], 0.7)
    output = capsys.readouterr().out
    assert "запас не подтверждён" in output and "запас 0.000000000" in output


def test_tuning_preserves_file_on_failure_then_writes_midpoint(tmp_path, monkeypatch):
    path = tmp_path / "threshold.txt"
    path.write_text("0.75\n")
    monkeypatch.setattr(config, "THRESHOLD_FILE", path)
    monkeypatch.setattr(config, "DATA", tmp_path)
    (tmp_path / "intents.yaml").write_text(
        "- {text: первый, expected: hours}\n- {text: второй, expected: null}\n"
    )
    with patch.object(tune_threshold, "Catalog") as factory:
        catalog = factory.return_value
        catalog.items = {ITEM.id: ITEM}
        catalog.scores.side_effect = [
            TimeoutError,
            [Match(ITEM, 0.78239), Match(ITEM, 0.77141)],
        ]
        with pytest.raises(TimeoutError):
            tune_threshold.main()
        assert path.read_text() == "0.75\n"
        tune_threshold.main()
        assert float(path.read_text()) == (0.78239 + 0.77141) / 2
