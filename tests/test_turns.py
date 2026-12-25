import asyncio
import time
from datetime import date
from datetime import time as at
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from stand.server import DOCTORS
from voice import booking, catalog, clinic, config, confirmation, llm, tts
from voice.app import app
from voice.assistant import Assistant, Templates
from voice.normalize import normalize

FACTS = {"name": "Клиника", "today": "2026-12-01", "hours": "С 9 до 20"}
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
    monkeypatch.setattr(clinic, "_request", AsyncMock(side_effect=AssertionError))
    monkeypatch.setattr(clinic, "get_facts", AsyncMock(return_value=FACTS))
    monkeypatch.setattr(clinic, "get_doctors", AsyncMock(return_value=DOCTORS))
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
        fixed = (*booking.prompts(DOCTORS), *confirmation.FIXED)
        calls = services.synthesize_wav.call_args_list
        assert len(calls) == 6 + len(fixed)
        assert [c.args[0] for c in calls[6:]] == [normalize(text) for text in fixed]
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
    llm.answer.assert_awaited_once_with(QUESTION, FACTS)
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
        assistant = Assistant(
            Mock(transcribe=lambda data: data.decode()), FACTS, Templates(DOCTORS), DOCTORS
        )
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


def make_assistant(services):
    assistant = Assistant(
        Mock(transcribe=lambda data: data.decode()), FACTS, Templates(DOCTORS), DOCTORS
    )
    services.synthesize_wav.reset_mock()
    catalog.embed.reset_mock()
    return assistant


def test_background_does_not_block_turns_or_mix_conversations(services, monkeypatch):
    async def scenario():
        started = {key: asyncio.Event() for key in ("smirnova", "ivanov")}
        release = {key: asyncio.Event() for key in started}

        async def lookup(doctor_id, day):
            started[doctor_id].set()
            await release[doctor_id].wait()
            return [at(14, 30)] if doctor_id == "smirnova" else [at(10, 30), at(9, 30)]

        lookup_mock = AsyncMock(side_effect=lookup)
        monkeypatch.setattr(clinic, "get_slots", lookup_mock)
        assistant = make_assistant(services)
        async with asyncio.timeout(4):
            one = await assistant.turn("one", "Запишите к Смирновой 5 декабря в 14:30".encode())
            await started["smirnova"].wait()
            (first_task,) = assistant.tasks
            first_log = assistant.turns[one["turn_id"]].journal
            assert first_log.source == "action" and first_log.score is None
            assert first_log.text == first_log.tts_text == "Сейчас проверю расписание."
            assert first_log.llm_calls == first_log.tts_calls == 0
            assert [m["kind"] for m in assistant.sessions["one"].messages] == ["reply"]
            two = await assistant.turn("two", "Запишите к Иванову 7 декабря в 10 утра".encode())
            await started["ivanov"].wait()
            (second_task,) = assistant.tasks - {first_task}
            assert assistant.turns[one["turn_id"]].audio is assistant.turns[two["turn_id"]].audio
            catalog.embed.assert_not_called()
            llm.answer.assert_not_called()
            services.synthesize_wav.assert_not_called()

            follow_up = await assistant.turn("one", "Какой у клиники режим работы?".encode())
            assert follow_up["source"] == "template"
            release["ivanov"].set()
            await second_task
            assert not first_task.done()
            assert len(assistant.sessions["one"].messages) == 2
            release["smirnova"].set()
            await first_task

        lookup_mock.assert_any_await("smirnova", date(2026, 12, 5))
        lookup_mock.assert_any_await("ivanov", date(2026, 12, 7))
        assert lookup_mock.await_count == services.synthesize_wav.call_count == 2
        for reply, expected in [
            (one, "Смирнова, 5 декабря в 14:30"),
            (two, "Иванов, 7 декабря в 09:30"),
        ]:
            session = assistant.sessions[reply["session_id"]]
            (msg,) = [m for m in session.messages if m["kind"] == "background"]
            assert msg["turn_id"] == reply["turn_id"]
            assert expected in msg["text"] and "Записать вас?" in msg["text"]
            assert msg["tts_text"] == normalize(msg["text"])
            assert not any(c.isdigit() for c in msg["tts_text"])
            assert msg["audio_url"] != reply["audio_url"]
        assert first_log.tts_calls == 0 and not assistant.tasks
        llm.answer.assert_not_called()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "result,expected",
    [
        ([], "Назовите другой день"),
        ([at(12), at(9)], "09:00"),
        (TimeoutError(), "Не удалось проверить расписание"),
        (ValueError(), "Не удалось проверить расписание"),
    ],
)
def test_background_outcomes(services, monkeypatch, result, expected):
    async def scenario():
        assistant = make_assistant(services)
        lookup = AsyncMock(side_effect=[result])
        monkeypatch.setattr(clinic, "get_slots", lookup)
        await assistant.turn("s", "Запишите к Смирновой на 6 декабря".encode())
        await asyncio.gather(*assistant.tasks)
        reply, message = assistant.sessions["s"].messages
        assert reply["kind"] == "reply" and message["kind"] == "background"
        assert expected in message["text"]
        assert ("error" in message) == isinstance(result, Exception)
        assert message["audio_url"] and message["tts_text"]
        lookup.assert_awaited_once()
        services.synthesize_wav.assert_called_once()

    asyncio.run(scenario())


def test_no_broken_audio_link_on_background_synthesis_error(services, monkeypatch):
    async def scenario():
        assistant = make_assistant(services)
        monkeypatch.setattr(clinic, "get_slots", AsyncMock(return_value=[at(10)]))
        monkeypatch.setattr(tts, "render", Mock(side_effect=RuntimeError()))
        await assistant.turn("s", "Запишите к Иванову завтра".encode())
        await asyncio.gather(*assistant.tasks)
        reply, message = assistant.sessions["s"].messages
        assert reply["audio_url"]
        assert message["audio_error"] and "audio_url" not in message
        assert "10:00" in message["text"]

    asyncio.run(scenario())


def test_shutdown_cancels_pending_lookup(services, monkeypatch):
    async def scenario():
        assistant = make_assistant(services)
        entered = asyncio.Event()

        async def lookup(*args):
            entered.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(clinic, "get_slots", lookup)
        await assistant.turn("s", "Запишите к Иванову завтра".encode())
        await asyncio.wait_for(entered.wait(), 2)
        (task,) = assistant.tasks
        await asyncio.wait_for(assistant.close(), 2)
        assert task.cancelled() and not assistant.tasks
        assert len(assistant.sessions["s"].messages) == 1
        services.synthesize_wav.assert_not_called()

    asyncio.run(scenario())


def test_only_complete_booking_starts_lookup(services, monkeypatch):
    async def scenario():
        assistant = make_assistant(services)
        lookup = AsyncMock()
        monkeypatch.setattr(clinic, "get_slots", lookup)
        for text in (
            "Хочу записаться на приём",
            "Запишите меня на завтра",
            "Запишите к Иванову",
            "Запишите к Иванову 32 декабря",
            "Запишите к Иванову завтра в 29:70",
        ):
            assert (await assistant.turn(text, text.encode()))["source"] == "clarify"
            assert not assistant.tasks
        llm.answer.assert_not_called()
        records = AsyncMock(return_value=[])
        monkeypatch.setattr(clinic, "get_appointments", records)
        for text in (
            "Отмените запись к Иванову завтра",
            "Перенесите мою запись к Иванову на завтра",
        ):
            records.reset_mock()
            reply = await assistant.turn(text, text.encode())
            assert reply["source"] == "action" and reply["background_expected"]
            await asyncio.gather(*assistant.tasks)
            records.assert_awaited_once_with(text)
            assert assistant.sessions[text].pending is None
        llm.answer.assert_not_called()
        text = "Не записывайте к Иванову на завтра"
        assert (await assistant.turn(text, text.encode()))["source"] == "generated"
        assert not assistant.tasks
        lookup.assert_not_called()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "fixture,doctor,day,free,expected",
    [
        ("book_full", "smirnova", "2026-12-05", ["14:00", "14:30"], "Смирнова, 5 декабря в 14:30"),
        ("book_busy", "ivanov", "2026-12-07", ["10:30", "09:30"], "Иванов, 7 декабря в 09:30"),
        ("book_sunday", "smirnova", "2026-12-06", [], "Назовите другой день"),
    ],
)
def test_booking_only_reads_schedule(services, client, fixture, doctor, day, free, expected):
    query = {"doctor_id": doctor, "date": day}
    clinic._request.side_effect = None
    clinic._request.return_value = {**query, "free": [f"{day}T{slot}" for slot in free]}
    reply = send(client, data=(FIXTURES / f"{fixture}.wav").read_bytes()).json()
    assert reply["source"] == "action"
    journal = client.get("/turns/" + reply["turn_id"]).json()
    assert journal["tts_calls"] == journal["llm_calls"] == 0
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        messages = client.get("/sessions/s1/messages").json()
        if len(messages) > 1:
            break
        time.sleep(0.01)
    first, offer = messages
    assert (first["kind"], offer["kind"]) == ("reply", "background")
    assert expected in offer["text"]
    assert client.get(offer["audio_url"]).content.startswith(b"RIFF")
    assert client.get("/turns/" + reply["turn_id"]).json() == journal
    clinic._request.assert_awaited_once_with("GET", "/slots", params=query)
    services.synthesize_wav.assert_called_once()
    catalog.embed.assert_not_called()
    llm.answer.assert_not_called()


@pytest.mark.parametrize(
    "report,specialty,urgent",
    [
        ("болит зуб", "терапевт", True),
        ("болят зубы", "терапевт", True),
        ("зубная боль", "терапевт", True),
        ("мне больно", "терапевт", True),
        ("ноет зуб", "терапевт", True),
        ("поменять пломбу", "терапевт", False),
        ("кариес, зуб не болит", "терапевт", False),
        ("на удаление", "хирург", False),
        ("болит зуб мудрости", "хирург", True),
        ("опухла щека", "хирург", False),
        ("щека опухла", "хирург", False),
        ("из-за брекетов больно", "ортодонт", True),
        ("исправление прикуса", "ортодонт", False),
        ("чистка зубов", "гигиенист", False),
        ("налёт", "гигиенист", False),
        ("ничего не болит", None, False),
    ],
)
def test_specialty_and_urgency_are_independent(report, specialty, urgent):
    result, pain = booking.complaint(report)
    assert result == specialty and bool(pain) is urgent


def test_collect_booking_without_generation_or_writes(services, monkeypatch):
    async def scenario():
        bot = make_assistant(services)
        lookup = AsyncMock(return_value=[at(11), at(9)])
        monkeypatch.setattr(clinic, "get_slots", lookup)
        for sid, questions, last, doctor, day, hour in [
            (
                "one",
                ["Хочу записаться", "К ортодонту Кузнецову", "На 32 декабря"],
                "На 10 декабря в 11:00",
                "kuznetsov",
                10,
                11,
            ),
            ("two", ["Хочу записаться", "Пока не знаю"], "У меня болит зуб", "smirnova", 1, 9),
            ("three", ["Хочу записаться на чистку"], "На 10 декабря в 11:00", "orlova", 10, 11),
        ]:
            lookup.reset_mock()
            services.synthesize_wav.reset_mock()
            replies = []
            for line in questions:
                reply = await bot.turn(sid, line.encode())
                replies.append(reply["text"])
                assert reply["source"] == "clarify" and not reply["background_expected"]
                assert bot.turns[reply["turn_id"]].audio.startswith(b"RIFF")
                assert not bot.tasks and bot.sessions[sid].pending is None
            lookup.assert_not_called()
            if sid == "one":
                assert replies == [booking.ASK_DOCTOR, booking.ASK_DATE, booking.BAD_DATE]
            if sid == "two":
                assert "беспокоит" in replies[0] and all(
                    d["surname"] in replies[1] for d in DOCTORS
                )
            if sid == "three":
                assert "гигиенист" in replies[0] and "день" in replies[0]
            services.synthesize_wav.assert_not_called()
            done = await bot.turn(sid, last.encode())
            assert done["source"] == "action" and done["background_expected"]
            if sid == "two":
                assert "терапевт" in done["text"]
            await asyncio.gather(*bot.tasks)
            lookup.assert_awaited_once_with(doctor, date(2026, 12, day))
            services.synthesize_wav.assert_called_once()
            session = bot.sessions[sid]
            pending = session.pending
            assert session.draft is None and pending.doctor_id == doctor
            assert pending.start.hour == hour and pending.start.day == day
            assert session.messages[-1]["turn_id"] == done["turn_id"]
            assert pending.label in session.messages[-1]["text"]
        for turn in bot.turns.values():
            assert turn.journal.llm_calls == turn.journal.tts_calls == 0
            assert turn.journal.tts_text == normalize(turn.journal.text)
        clinic._request.assert_not_called()
        catalog.embed.assert_not_called()
        llm.answer.assert_not_called()

    asyncio.run(scenario())


def test_draft_isolation_and_information_during_collection(services, monkeypatch):
    async def scenario():
        bot = make_assistant(services)
        lookup = AsyncMock(return_value=[at(11), at(15)])
        monkeypatch.setattr(clinic, "get_slots", lookup)
        await bot.turn("a", "Запишите на 9 декабря в 15:00".encode())
        await bot.turn("b", "Запишите к Иванову".encode())
        info = await bot.turn("a", "Сколько стоит профессиональная чистка зубов?".encode())
        assert info["source"] == "template"
        draft = bot.sessions["a"].draft
        assert draft.doctor_id is None and draft.day == date(2026, 12, 9)
        assert bot.sessions["b"].draft.doctor_id == "ivanov"
        await bot.turn("b", "К Кузнецову".encode())
        await bot.turn("a", "На 10 декабря".encode())
        lookup.assert_not_called()
        await asyncio.gather(
            bot.turn("a", "К Орловой".encode()), bot.turn("b", "На 11 декабря в 11".encode())
        )
        await asyncio.gather(*bot.tasks)
        assert bot.sessions["a"].pending.start.isoformat() == "2026-12-10T15:00:00"
        assert bot.sessions["b"].pending.start.isoformat() == "2026-12-11T11:00:00"
        lookup.assert_any_await("orlova", date(2026, 12, 10))
        lookup.assert_any_await("kuznetsov", date(2026, 12, 11))
        clinic._request.assert_not_called()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "lines,doctor,day,hour",
    [
        (
            [
                "Запишите на 10 декабря",
                "На 32 декабря в 11:00",
                "У меня болит зуб",
                "На 12 декабря",
            ],
            "smirnova",
            12,
            11,
        ),
        (["Запишите к Иванову на завтра в 25:00", "На 10 декабря", "В 15:00"], "ivanov", 10, 15),
        (["Запишите к хирургу Смирновой, болит зуб", "К Иванову"], "ivanov", 1, 9),
        (["Запишите к Иванову", "У меня болит зуб"], "ivanov", 1, 9),
        (["Хочу записаться на удаление зуба мудрости", "Он сильно болит"], "ivanov", 1, 9),
        (["Запишите на брекеты", "Мне больно"], "kuznetsov", 1, 9),
        (["Запишите на удаление", "К Орловой завтра"], "orlova", 2, 9),
        (["Запишите на чистку", "К Иванову на 10 декабря в 15"], "ivanov", 10, 15),
        (["Запишите к Иванову в декабре, болит зуб", "На 10 декабря"], "ivanov", 10, 9),
        (["Запишите на число, болит зуб", "На 10 декабря"], "smirnova", 10, 9),
        (["Запишите в 11:00", "В 15:00", "К Иванову завтра"], "ivanov", 2, 15),
    ],
)
def test_preserve_valid_fields_and_block_bad_inputs(
    services, monkeypatch, lines, doctor, day, hour
):
    async def scenario():
        bot = make_assistant(services)
        lookup = AsyncMock(return_value=[at(15), at(11), at(9)])
        monkeypatch.setattr(clinic, "get_slots", lookup)
        for line in lines[:-1]:
            reply = await bot.turn("s", line.encode())
            assert reply["source"] == "clarify" and not bot.tasks
        lookup.assert_not_called()
        last = await bot.turn("s", lines[-1].encode())
        assert last["source"] == "action"
        await asyncio.gather(*bot.tasks)
        lookup.assert_awaited_once_with(doctor, date(2026, 12, day))
        assert bot.sessions["s"].pending.start.hour == hour
        clinic._request.assert_not_called()

    asyncio.run(scenario())
