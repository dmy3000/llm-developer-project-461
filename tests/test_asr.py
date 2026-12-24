import csv
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import wer
from voice import config
from voice.asr import make_recognizer


@pytest.mark.parametrize(
    ("ref", "text", "errors"),
    [
        ("«Смирновой» в 14:30.", "смирновой В 14:30!", 0),
        ("на 5 декабря", "на 6 декабря", 1),
        ("на 5 декабря", "на 5", 1),
        ("на 5 декабря", "на утро 5 декабря", 1),
        ("не отменять", "", 2),
        ("врач", "другой врач в отпуске", 3),
    ],
)
def test_word_errors(ref, text, errors):
    assert wer.distance(wer.words(ref), wer.words(text)) == errors
    assert len(wer.words("В 14:30.")) == 2


def test_model_reused_and_temporary_files_removed(monkeypatch):
    paths = []

    def transcribe(filename):
        path = Path(filename)
        paths.append(path)
        assert path.suffix == ".wav" and path.read_bytes() == b"wav"
        if len(paths) == 2:
            raise RuntimeError("сбой модели")
        return {"e2e": SimpleNamespace(text="5 декабря."), "raw": SimpleNamespace(text="пятое")}

    load = Mock(return_value=SimpleNamespace(transcribe=transcribe))
    monkeypatch.setitem(sys.modules, "gigaam", SimpleNamespace(load_model=load))
    monkeypatch.setattr(config, "ASR_PROVIDER", "gigaam")
    monkeypatch.setattr(config, "GIGAAM_MODEL", "v4_rnnt")
    provider = make_recognizer()
    assert provider.transcribe(b"wav") == "5 декабря."
    with pytest.raises(RuntimeError, match="сбой модели"):
        provider.transcribe(b"wav")
    load.assert_called_once_with("v4_rnnt", device="cpu")
    assert len(set(paths)) == 2 and not any(p.exists() for p in paths)


def test_fixture_works_without_model_but_cannot_measure_wer(monkeypatch):
    monkeypatch.setitem(sys.modules, "gigaam", None)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(config, "ASR_PROVIDER", "fixture")
    root = config.DATA / "asr"
    monkeypatch.setattr(config, "ASR_FIXTURES", str(root / "fixtures.json"))
    assert make_recognizer().transcribe((root / "asr01.wav").read_bytes()).startswith("Запишите")
    with pytest.raises(ValueError, match="gigaam"):
        wer.main()


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    root = tmp_path / "data" / "asr"
    (root / "my").mkdir(parents=True)
    for folder, text in [(root, "Понедельник."), (root / "my", "На завтра утром.")]:
        (folder / "reference.tsv").write_text(f"test.wav\t{text}\n", encoding="utf-8")
        (folder / "test.wav").write_bytes(text.encode())
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "DATA", root.parent)
    monkeypatch.setattr(config, "ASR_PROVIDER", "gigaam")
    return tmp_path / "docs" / "wer.tsv"


def test_nested_corpus_and_weighted_total(corpus, monkeypatch, capsys):
    model = Mock()
    model.transcribe.side_effect = lambda wav: wav.decode().replace("Понедельник", "Вторник")
    factory = Mock(return_value=model)
    monkeypatch.setattr(wer, "make_recognizer", factory)
    wer.main()
    factory.assert_called_once_with()
    output = capsys.readouterr().out
    assert "data/asr/my — WER 0.00%" in output
    assert "Итого — WER 25.00% (1/4)" in output
    with corpus.open(encoding="utf-8") as file:
        header, *records, total = csv.reader(file, delimiter="\t")
    assert header == ["файл", "эталон", "распознано", "ошибок", "слов", "секунд"]
    assert {row[0] for row in records} == {"test.wav", "my/test.wav"}
    assert all(float(row[5]) >= 0 for row in records)
    assert total == ["итого", "", "", "1", "4", ""]


def test_model_failure_keeps_previous_report(corpus, monkeypatch):
    corpus.parent.mkdir()
    corpus.write_text("старый отчёт", encoding="utf-8")
    model = Mock()
    model.transcribe.side_effect = ["текст", RuntimeError("сбой")]
    monkeypatch.setattr(wer, "make_recognizer", lambda: model)
    with pytest.raises(RuntimeError, match="сбой"):
        wer.main()
    assert corpus.read_text(encoding="utf-8") == "старый отчёт"


@pytest.mark.parametrize(
    "line",
    [
        "",
        "test.wav\t...",
        "bad",
        "../test.wav\tслово",
        "test.wav\tа\ntest.wav\tб",
    ],
)
def test_invalid_manifest(corpus, line):
    root = config.DATA / "asr"
    (root / "reference.tsv").write_text(line, encoding="utf-8")
    with pytest.raises(ValueError):
        wer.references(root)


def test_missing_wav(corpus):
    root = config.DATA / "asr"
    (root / "reference.tsv").write_text("missing.wav\tтекст", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        wer.references(root)
