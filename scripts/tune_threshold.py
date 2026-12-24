"""Подбор порога по размеченным вопросам стоматологии."""

from itertools import groupby

import yaml

from voice import config
from voice.catalog import Catalog, Match


def predict(match: Match, threshold: float) -> str | None:
    item = match.at(threshold).item
    return item.id if item else None


def best_threshold(pairs: list[tuple[str | None, Match]]) -> tuple[float, float]:
    """Середина самого широкого интервала максимальной точности."""
    if not pairs or any(m.item is None or not -1 <= m.score <= 1 for _, m in pairs):
        raise ValueError("Нужны исходные результаты поиска с косинусной близостью")

    def hits(threshold: float) -> int:
        return sum(predict(m, threshold) == expected for expected, m in pairs)

    # При сравнении >= решения постоянны на (left, right]. Объединяем
    # соседние интервалы равной точности, но не разделённые провалом.
    edges = sorted({-1.0, 1.0, *(m.score for _, m in pairs)})
    left = -1.0
    candidates = []
    for count, group in groupby(edges, key=hits):
        right = max(group)
        middle = (left + right) / 2
        # У соседних float середина может округлиться к исключённой границе.
        candidates.append((count, right - left, middle if middle > left else right))
        left = right

    count, _, threshold = max(candidates)
    if hits(threshold) != count:
        raise ArithmeticError("Выбранный порог не воспроизводит лучшую точность")
    return threshold, count / len(pairs)


def show_margins(texts: list[str], matches: list[Match], threshold: float) -> None:
    rows = [(m.score, text) for text, m in zip(texts, matches, strict=True)]
    below = max((row for row in rows if row[0] < threshold), default=None)
    above = min((row for row in rows if row[0] >= threshold), default=None)
    for label, edge in (("Ниже", below), ("На пороге или выше", above)):
        if edge is None:
            print(f"{label} нет вопросов, запас не подтверждён")
        else:
            score, text = edge
            print(f"{label} — {text}  {score:.9f}  запас {abs(score - threshold):.9f}")


def main() -> None:
    intents = yaml.safe_load((config.DATA / "intents.yaml").read_text(encoding="utf-8"))
    texts = [row["text"] for row in intents]
    expected = [row["expected"] for row in intents]
    if not texts or len(set(texts)) != len(texts):
        raise ValueError("Нужен непустой набор разных вопросов")
    catalog = Catalog()
    if any(key is not None and key not in catalog.items for key in expected):
        raise ValueError("В разметке есть неизвестная заготовка")

    matches = catalog.scores(texts)
    pairs = list(zip(expected, matches, strict=True))
    threshold, accuracy = best_threshold(pairs)
    print("Вопрос\tБлижайшая\tБлизость\tОжидание\tРешение")
    correct = 0
    for text, (target, match) in zip(texts, pairs, strict=True):
        result = predict(match, threshold)
        correct += result == target
        print(text, match.item.id, f"{match.score:.9f}", target, result, sep="\t")
    print(f"Лучший порог {threshold}  Точность {correct}/{len(pairs)} ({accuracy:.2%})")
    show_margins(texts, matches, threshold)
    config.THRESHOLD_FILE.write_text(f"{threshold}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
