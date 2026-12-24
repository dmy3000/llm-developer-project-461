import asyncio
import time
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from voice import catalog, clinic, config, llm, tts
from voice.app import app
from voice.assistant import Assistant, Templates
from voice.normalize import normalize

FIXTURES = Path(__file__).parent / "fixtures"
RECORDING = (FIXTURES / "generated_braces.wav").read_bytes()
QUESTION = "Подойдут ли мне брекеты в сорок лет?"


def send(client, session="s1", data=RECORDING):
    return client.post(
        "/turns", data={"session_id": session}, files={"audio": ("input.wav", data, "audio/wav")}
    )


@pytest.fixture
def services(monkeypatch):
    entries = yaml.safe_load((config.DATA / "catalog.yaml").read_text(encoding="utf-8"))
    owners = {text: i for i, row in enumerate(entries) for text in row["examples"]}
    vectors = np.eye(len(entries) + 1)

    def embed(texts):
        return vectors[[owners.get(text, -1) for text in texts]]

    monkeypatch.setattr(catalog, "embed", Mock(side_effect=embed))
    monkeypatch.setattr(config, "MATCH_THRESHOLD", 0.8)
    monkeypatch.setattr(config, "ASR_PROVIDER", "fixture")
    monkeypatch.setattr(
        config, "ASR_FIXTURES", str(config.ROOT / "tests/fixtures/transcripts.json")
    )
    monkeypatch.setattr(clinic, "get_facts", AsyncMock(return_value={"name": "Клиника"}))
    monkeypatch.setattr(llm, "answer", AsyncMock(return_value=("С 9 до 20.", 11)))
    voice = Mock()

    def write(text, wav):
        wav.setparams((1, 2, 22050, 0, "NONE", ""))
        wav.writeframes(text.encode("utf-16-le"))

    voice.synthesize_wav.side_effect = write
    monkeypatch.setattr(tts, "_voice", Mock(return_value=voice))
    return voice


@pytest.fixture
def client(services):
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert services.synthesize_wav.call_count == 6
        services.synthesize_wav.reset_mock()
        catalog.embed.reset_mock()
        yield client


def test_turn_contract_and_actual_calls(services, client):
    start = time.time()
    result = send(client)
    assert result.status_code == 200
    reply = result.json()
    log = client.get("/turns/" + reply["turn_id"]).json()
    assert reply["source"] == log["source"] == "generated"
    assert log["transcript"] == QUESTION
    assert reply["session_id"] == "s1"
    assert log["text"] == reply["text"] == "С 9 до 20."
    assert log["tts_text"] == "С девяти до двадцати."
    llm.answer.assert_awaited_once_with(QUESTION, {"name": "Клиника"})
    services.synthesize_wav.assert_called_once()
    assert services.synthesize_wav.call_args.args[0] == log["tts_text"]
    assert log["llm_calls"] == log["tts_calls"] == 1
    assert log["llm_tokens"] == 11
    times = log["latency_ms"]
    assert log["score"] == 0
    catalog.embed.assert_called_once_with([QUESTION])
    stages = ("asr", "route", "llm", "tts")
    assert all(times[k] >= 0 for k in stages)
    assert times["total"] >= sum(times[k] for k in stages)
    assert reply["audio_url"].startswith("/audio/")
    wav = client.get(reply["audio_url"])
    assert wav.headers["content-type"] == "audio/wav" and wav.content[:4] == b"RIFF"
    (message,) = client.get("/sessions/s1/messages").json()
    assert message["kind"] == "reply" and start <= message["at"] <= time.time()
    assert message.items() >= reply.items()
    assert client.get("/sessions/s2/messages").json() == []
    assert client.get("/turns/missing").status_code == 404
    assert client.get("/audio/missing.wav").status_code == 404
    assert client.get("/audio/input.wav").status_code == 404
    clinic.get_facts.assert_awaited_once()


@pytest.mark.parametrize(
    "session,data",
    [
        ("  ", RECORDING),
        ("s", b""),
        ("s", b"RIFF"),
        ("s", RECORDING[:-1]),
        ("s", RECORDING[:-1] + bytes([RECORDING[-1] ^ 1])),
    ],
)
def test_invalid_input_never_reaches_generation(services, client, session, data):
    assert send(client, session, data).status_code == 422
    catalog.embed.assert_not_called()
    assert not app.state.assistant.turns
    llm.answer.assert_not_awaited()
    services.synthesize_wav.assert_not_called()


@pytest.mark.parametrize("stage", ["asr", "route", "llm", "tts"])
def test_failed_turn_is_not_published_or_retried(services, client, stage):
    assistant = app.state.assistant
    if stage == "asr":
        assistant.recognizer.transcribe = Mock(side_effect=RuntimeError())
    elif stage == "route":
        catalog.embed.side_effect = TimeoutError()
    elif stage == "llm":
        llm.answer.side_effect = TimeoutError()
    else:
        services.synthesize_wav.side_effect = RuntimeError()
    assert send(client).status_code == 502
    assert not assistant.turns
    assert client.get("/sessions/s1/messages").json() == []
    assert llm.answer.await_count == int(stage in {"llm", "tts"})
    assert services.synthesize_wav.call_count == int(stage == "tts")


def test_clinic_unavailable(services):
    clinic.get_facts.side_effect = TimeoutError()
    with pytest.raises(TimeoutError), TestClient(app):
        pytest.fail("Запуск без фактов клиники")
    tts._voice.assert_not_called()


def test_session_order_and_isolation(services):
    async def scenario():
        started, release = asyncio.Event(), asyncio.Event()

        async def answer(question, facts):
            if question == "А":
                started.set()
                await release.wait()
            return question, 1

        llm.answer.side_effect = answer
        assistant = Assistant(Mock(transcribe=lambda data: data.decode()), {}, Templates())
        services.synthesize_wav.reset_mock()
        first = asyncio.create_task(assistant.turn("one", "А".encode()))
        await asyncio.wait_for(started.wait(), 3)
        second = asyncio.create_task(assistant.turn("one", "Б".encode()))
        other = await asyncio.wait_for(assistant.turn("two", "В".encode()), 3)
        assert not second.done()
        assert assistant.sessions["one"].messages == []
        release.set()
        a, b = await asyncio.gather(first, second)
        assert [m["text"] for m in assistant.sessions["one"].messages] == ["А", "Б"]
        assert [m["text"] for m in assistant.sessions["two"].messages] == ["В"]
        assert len({r["turn_id"] for r in (a, b, other)}) == len(assistant.turns) == 3
        assert llm.answer.await_count == services.synthesize_wav.call_count == 3

    asyncio.run(scenario())


def test_all_catalog_answers_are_prepared_once(services, client, monkeypatch):
    assistant = app.state.assistant
    entries = yaml.safe_load((config.DATA / "catalog.yaml").read_text(encoding="utf-8"))
    recognize = Mock(side_effect=[entry["examples"][0] for entry in entries])
    monkeypatch.setattr(assistant.recognizer, "transcribe", recognize)
    for entry in entries:
        reply = send(client).json()
        turn = assistant.turns[reply["turn_id"]]
        assert reply["source"] == "template"
        assert reply["text"] == entry["answer"]
        assert turn.journal.tts_text == normalize(entry["answer"])
        assert turn.audio is assistant.templates.audio[entry["id"]][1]
        assert turn.journal.llm_calls == turn.journal.tts_calls == 0
    assert catalog.embed.call_count == len(entries) == 6
    llm.answer.assert_not_called()
    services.synthesize_wav.assert_not_called()


def test_templates_reuse_prepared_audio_across_sessions(services, client):
    assistant = app.state.assistant
    prepared = assistant.templates.audio
    assert len(prepared) == len({wav for _, wav in prepared.values()}) == 6
    replies = []
    for session, fixture, key in [
        ("one", "template_price", "price_cleaning"),
        ("two", "template_price", "price_cleaning"),
        ("one", "template_hours", "hours"),
    ]:
        reply = send(client, session, (FIXTURES / f"{fixture}.wav").read_bytes()).json()
        replies.append(reply)
        turn = assistant.turns[reply["turn_id"]]
        log = client.get("/turns/" + reply["turn_id"]).json()
        text = assistant.templates.catalog.items[key].answer
        assert log["text"] == reply["text"] == text
        assert log["tts_text"] == prepared[key][0] == normalize(text)
        assert turn.audio is prepared[key][1]
        assert client.get(reply["audio_url"]).content == turn.audio
        assert log["source"] == reply["source"] == "template"
        assert log["score"] == 1
        assert log["llm_calls"] == log["llm_tokens"] == log["tts_calls"] == 0
        times = log["latency_ms"]
        assert times["llm"] == times["tts"] == 0
        assert times["total"] >= times["asr"] + times["route"] > 0
    assert len({r["turn_id"] for r in replies}) == len({r["audio_url"] for r in replies}) == 3
    for session in ("one", "two"):
        history = client.get(f"/sessions/{session}/messages").json()
        assert [m["turn_id"] for m in history] == [
            r["turn_id"] for r in replies if r["session_id"] == session
        ]
    assert catalog.embed.call_count == 3
    llm.answer.assert_not_called()
    services.synthesize_wav.assert_not_called()


@pytest.mark.parametrize("score,source", [(0.8, "template"), (0.799999, "generated")])
def test_route_uses_unrounded_score(services, client, monkeypatch, score, source):
    templates = app.state.assistant.templates
    match = catalog.Match(templates.catalog.items["hours"], score)
    monkeypatch.setattr(templates.catalog, "scores", Mock(return_value=[match]))
    reply = send(client, data=(FIXTURES / "template_hours.wav").read_bytes()).json()
    assert reply["source"] == source
    assert client.get("/turns/" + reply["turn_id"]).json()["score"] == score
    assert (
        llm.answer.await_count == services.synthesize_wav.call_count == int(source == "generated")
    )


def test_failed_preparation_prevents_startup(services, monkeypatch):
    monkeypatch.delattr(app.state, "assistant", raising=False)
    write = services.synthesize_wav.side_effect

    def fail_third(text, wav):
        if services.synthesize_wav.call_count == 3:
            raise RuntimeError("Piper")
        write(text, wav)

    services.synthesize_wav.side_effect = fail_third
    with pytest.raises(RuntimeError, match="озвучить заготовку"), TestClient(app):
        pytest.fail("Запуск с неполным каталогом")
    assert services.synthesize_wav.call_count == 3
    assert not hasattr(app.state, "assistant")
    llm.answer.assert_not_called()
