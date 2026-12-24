"""Оценка GigaAM по всем наборам data/asr/**/reference.tsv."""

import csv
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from voice import config
from voice.asr import make_recognizer
from voice.asr.base import Recognizer


def words(text: str) -> list[str]:
    # Удаляем пунктуацию внутри слова, чтобы 14:30 осталось одним токеном.
    return "".join(c for c in text.lower() if not unicodedata.category(c).startswith("P")).split()


def distance(reference: list[str], hypothesis: list[str]) -> int:
    """Минимальное число замен, пропусков и вставок слов."""
    previous = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, 1):
        current = [i]
        for j, actual in enumerate(hypothesis, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (expected != actual),
                )
            )
        previous = current
    return previous[-1]


@dataclass(frozen=True)
class Result:
    path: Path
    reference: str
    transcript: str
    errors: int
    count: int
    seconds: float


def references(root: Path) -> dict[Path, str]:
    items = {}
    for manifest in sorted(root.rglob("reference.tsv")):
        lines = manifest.read_text(encoding="utf-8-sig").splitlines()
        if not lines:
            raise ValueError(f"Пустой набор {manifest}")
        for number, line in enumerate(lines, 1):
            fields = line.split("\t")
            if len(fields) != 2 or not words(fields[1]):
                raise ValueError(f"Неверный эталон {manifest}, строка {number}")
            name, text = fields
            path = manifest.parent / name
            if (
                not path.resolve().is_relative_to(root.resolve())
                or path.is_symlink()
                or Path(name).name != name
                or path.suffix.lower() != ".wav"
            ):
                raise ValueError(f"Ожидалось имя WAV рядом с {manifest}, строка {number}")
            if not path.is_file():
                raise FileNotFoundError(path)
            if path in items:
                raise ValueError(f"Повторный эталон для {path}")
            items[path] = text
    if not items:
        raise ValueError(f"Нет эталонов в {root}")
    return items


def measure(path: Path, reference: str, recognizer: Recognizer, root: Path) -> Result:
    wav = path.read_bytes()
    start = perf_counter()
    transcript = recognizer.transcribe(wav)
    elapsed = perf_counter() - start
    expected = words(reference)
    errors = distance(expected, words(transcript))
    return Result(path.relative_to(root), reference, transcript, errors, len(expected), elapsed)


def totals(rows: list[Result]) -> tuple[int, int]:
    return sum(row.errors for row in rows), sum(row.count for row in rows)


def save_report(report: Path, rows: list[Result]) -> None:
    report.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=report.parent, delete_on_close=False
    ) as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(["файл", "эталон", "распознано", "ошибок", "слов", "секунд"])
        for row in rows:
            writer.writerow(
                [
                    row.path.as_posix(),
                    row.reference,
                    row.transcript,
                    row.errors,
                    row.count,
                    f"{row.seconds:.4f}",
                ]
            )
        writer.writerow(["итого", "", "", *totals(rows), ""])
        output.close()
        Path(output.name).replace(report)


def print_wer(label: str, rows: list[Result]) -> None:
    errors, count = totals(rows)
    print(f"{label} — WER {errors / count:.2%} ({errors}/{count})")


def main() -> None:
    if config.ASR_PROVIDER != "gigaam":
        raise ValueError("Для измерения WER нужен ASR_PROVIDER=gigaam")
    root = config.DATA / "asr"
    items = references(root)
    recognizer = make_recognizer()
    rows = []
    groups = defaultdict(list)
    for path, reference in items.items():
        row = measure(path, reference, recognizer, root)
        rows.append(row)
        groups[row.path.parent].append(row)
        print(f"{row.path}  {row.seconds:.4f} с  {row.transcript}")
    save_report(config.ROOT / "docs" / "wer.tsv", rows)
    for folder, group in groups.items():
        print_wer(str(Path("data/asr") / folder), group)
    print_wer("Итого", rows)


if __name__ == "__main__":
    main()
