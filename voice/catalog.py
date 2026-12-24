"""Поиск по ближайшему примеру и выбор заготовки по порогу."""

from dataclasses import dataclass

import numpy as np
import yaml

from voice import config
from voice.embeddings import embed


@dataclass(frozen=True)
class Item:
    id: str
    answer: str


@dataclass(frozen=True)
class Match:
    item: Item | None
    score: float

    def at(self, threshold: float) -> Match:
        return self if self.score >= threshold else Match(None, self.score)


class Catalog:
    def __init__(self) -> None:
        entries = yaml.safe_load((config.DATA / "catalog.yaml").read_text(encoding="utf-8"))
        self.items: dict[str, Item] = {}
        self._owners: list[Item] = []
        examples = []
        for entry in entries:
            item = Item(entry["id"], entry["answer"])
            if not item.id or item.id in self.items or not item.answer.strip():
                raise ValueError(f"Некорректная заготовка {item.id}")
            samples = entry["examples"]
            if not isinstance(samples, list) or not samples:
                raise ValueError(f"Нет примеров для {item.id}")
            self.items[item.id] = item
            examples.extend(samples)
            self._owners.extend([item] * len(samples))
        self._vectors = embed(examples)

    def scores(self, texts: list[str]) -> list[Match]:
        if not texts:
            return []
        similarities = np.clip(embed(texts) @ self._vectors.T, -1.0, 1.0)
        return [
            Match(self._owners[index], float(row[index]))
            for row, index in zip(similarities, similarities.argmax(axis=1), strict=True)
        ]

    def match(self, text: str) -> Match:
        return self.scores([text])[0].at(config.MATCH_THRESHOLD)
