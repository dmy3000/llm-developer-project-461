import re
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from voice import config
from voice.catalog import Catalog, Match
from voice.embeddings import embed


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(config, "EMBED_BASE_URL", "http://localhost:9001/v1")
    monkeypatch.setattr(config, "EMBED_MODEL", "test-model")
    with patch("voice.embeddings.OpenAI") as factory:
        yield factory, factory.return_value.__enter__.return_value.embeddings.create


def response(*vectors):
    return SimpleNamespace(
        data=[SimpleNamespace(index=i, embedding=v) for i, v in reversed(list(enumerate(vectors)))]
    )


def test_catalog_index_and_queries(client, tmp_path, monkeypatch):
    factory, create = client
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(config, "MATCH_THRESHOLD", 0.6)
    (tmp_path / "catalog.yaml").write_text(
        "- {id: hours, answer: Утром, examples: [Когда, Во сколько]}\n"
        "- {id: price, answer: Рубль, examples: [Цена]}\n"
    )
    create.side_effect = [
        response([0, -5], [2, 0], [0, 3]),
        response([0, 2], [4, 0], [1, 1]),
        response([-4, 3]),
        response([-10, 0]),
    ]
    catalog = Catalog()
    hours, price = catalog.items["hours"], catalog.items["price"]
    assert catalog.scores([]) == []
    first, second, tie = catalog.scores(["Сколько", "Когда приём", "Оба"])
    assert first == Match(price, 1) and second == Match(hours, 1)
    assert tie.item == hours and tie.score == pytest.approx(2**-0.5)
    assert catalog.match("Ровно порог") == Match(price, 0.6)
    assert catalog.match("Мимо") == Match(None, 0)
    prefix = "Instruct: Найди типовой вопрос пациента стоматологии с тем же смыслом\nQuery: "
    assert [c.kwargs["input"] for c in create.call_args_list] == [
        [prefix + text for text in batch]
        for batch in [
            ["Когда", "Во сколько", "Цена"],
            ["Сколько", "Когда приём", "Оба"],
            ["Ровно порог"],
            ["Мимо"],
        ]
    ]
    assert all(c.kwargs["base_url"] == config.EMBED_BASE_URL for c in factory.call_args_list)
    assert all(c.kwargs["model"] == config.EMBED_MODEL for c in create.call_args_list)


@pytest.mark.parametrize(
    "vectors",
    [[], [[]], [[0, 0]], [[np.inf]], [[np.nan]], [["1"]], [[1], [2]]],
)
def test_invalid_embeddings(client, vectors):
    _, create = client
    create.return_value = response(*vectors)
    with pytest.raises(ValueError):
        embed(["Вопрос"])


def test_inconsistent_dimensions(client):
    _, create = client
    create.return_value = response([1], [1, 2])
    with pytest.raises(ValueError):
        embed(["Первый", "Второй"])


def test_controls_are_not_catalog_examples():
    def normalize(text):
        return re.sub(r"[\W_]+", "", text.casefold().replace("ё", "е"))

    intents = yaml.safe_load((config.DATA / "intents.yaml").read_text())
    entries = yaml.safe_load((config.DATA / "catalog.yaml").read_text())
    examples = {normalize(text) for entry in entries for text in entry["examples"]}
    assert examples.isdisjoint(normalize(row["text"]) for row in intents)
