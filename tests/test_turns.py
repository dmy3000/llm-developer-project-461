import asyncio
import time
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient

from voice import clinic, config, llm, tts
from voice.app import app
from voice.assistant import Assistant

RECORDING = (Path(__file__).parent / "fixtures" / "template_hours.wav").read_bytes()
QUESTION = "Какой у клиники режим работы?"


def send(client, session="s1", data=RECORDING):
    return client.post(
        "/turns", data={"session_id": session}, files={"audio": ("input.wav", data, "audio/wav")}
    )


@pytest.fixture
def services(monkeypatch):
    monkeypatch.setattr(config, "ASR_PROVIDER", "fixture")
    monkeypatch.setattr(
        config, "ASR_FIXTURES", str(config.ROOT / "tests/fixtures/transcripts.json")
    )
    monkeypatch.setattr(clinic, "get_facts", AsyncMock(return_value={"name": "Клиника"}))
    monkeypatch.setattr(llm, "answer", AsyncMock(return_value=("С 9 до 20.", 11)))
    voice = Mock()

    def write(text, wav):
        wav.setparams((1, 2, 22050, 0, "NONE", ""))
        wav.writeframes(b"\x01\x00")

    voice.synthesize_wav.side_effect = write
    monkeypatch.setattr(tts, "_voice", Mock(return_value=voice))
    return voice


def test_turn_contract_and_actual_calls(services):
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        services.synthesize_wav.assert_not_called()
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
        assert all(times[k] >= 0 for k in ("asr", "llm", "tts"))
        assert times["total"] >= sum(times[k] for k in ("asr", "llm", "tts"))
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
def test_invalid_input_never_reaches_generation(services, session, data):
    with TestClient(app) as client:
        assert send(client, session, data).status_code == 422
        assert not app.state.assistant.turns
        llm.answer.assert_not_awaited()
        services.synthesize_wav.assert_not_called()


@pytest.mark.parametrize("stage", ["asr", "llm", "tts"])
def test_failed_turn_is_not_published_or_retried(services, stage):
    with TestClient(app) as client:
        assistant = app.state.assistant
        if stage == "asr":
            assistant.recognizer.transcribe = Mock(side_effect=RuntimeError())
        elif stage == "llm":
            llm.answer.side_effect = TimeoutError()
        else:
            services.synthesize_wav.side_effect = RuntimeError()
        assert send(client).status_code == 502
        assert not assistant.turns
        assert client.get("/sessions/s1/messages").json() == []
        assert llm.answer.await_count == int(stage != "asr")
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
        assistant = Assistant(Mock(transcribe=lambda data: data.decode()), {})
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
