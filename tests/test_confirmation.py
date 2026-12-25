import asyncio
from datetime import time
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import httpx
import pytest

from stand import server
from stand.server import DOCTORS
from voice import clinic, confirmation, tts
from voice.assistant import Assistant, Templates

BOOK = "Запишите к Смирновой 5 декабря в 14:30"
OTHER = "Запишите к Иванову 7 декабря в 10 утра"
ROW = {"id": "a1", "doctor_id": "smirnova", "patient": "s", "start": "2026-12-05T14:00"}


@pytest.fixture
def bot(monkeypatch):
    monkeypatch.setattr(clinic, "get_slots", AsyncMock(return_value=[time(14), time(15)]))
    monkeypatch.setattr(clinic, "_request", AsyncMock(return_value=ROW))
    monkeypatch.setattr(tts, "render", Mock(side_effect=lambda text: (text, b"wav")))
    templates = Mock(spec=Templates)
    templates.fixed = {
        text: (text, b"cached") for text in ("Сейчас проверю расписание.", *confirmation.FIXED)
    }
    return Assistant(Mock(transcribe=bytes.decode), {"today": "2026-12-01"}, templates, DOCTORS)


async def finish(bot):
    await asyncio.wait_for(asyncio.gather(*bot.tasks), 3)


async def offer(bot, sid="s"):
    reply = await bot.turn(sid, BOOK.encode())
    assert reply["background_expected"]
    await finish(bot)
    pending = bot.sessions[sid].pending
    assert pending.offer_turn_id == reply["turn_id"] and pending.kind == "book"
    assert pending.start.isoformat(timespec="minutes") == ROW["start"]
    assert UUID(pending.idempotency_key).version == 4
    assert pending.idempotency_key not in str(bot.sessions[sid].messages)
    return pending


def test_decision_priority_and_scope(bot):
    async def scenario():
        pending = await offer(bot)
        for text in ("Да, записывайте", "нет"):
            reply = await bot.turn("other", text.encode())
            assert (reply["source"], reply["text"]) == ("clarify", confirmation.EMPTY)
        for text in (
            "Да, но нет",
            "да не надо",
            "давайте",
            "неделя",
            "The.",
            "Yeah",
            "не знаю",
            "да, лучше завтра",
        ):
            reply = await bot.turn("s", text.encode())
            assert (reply["source"], reply["text"]) == ("clarify", confirmation.ASK)
            assert not reply["background_expected"] and bot.sessions["s"].pending is pending
        reply = await bot.turn("s", "«НЕТ», спасибо".encode())
        assert reply["source"] == "action" and not reply["background_expected"]
        assert bot.sessions["s"].pending is None
        assert (await bot.turn("s", "да".encode()))["source"] == "clarify"
        assert not bot.tasks
        clinic._request.assert_not_called()
        assert (await offer(bot)).idempotency_key != pending.idempotency_key
        assert (await offer(bot, "other")).idempotency_key != bot.sessions[
            "s"
        ].pending.idempotency_key

    asyncio.run(scenario())


def test_overlapping_confirmations_and_late_refusal(bot):
    async def scenario():
        started, release = asyncio.Event(), asyncio.Event()

        async def create(*args, **kwargs):
            started.set()
            await release.wait()
            return ROW

        clinic._request.side_effect = create
        pending = await offer(bot)
        await bot.turn("s", b"Yeah")
        first, second = await asyncio.wait_for(
            asyncio.gather(
                bot.turn("s", "«ДА», записывайте.".encode()),
                bot.turn("s", "да, подтверждаю".encode()),
            ),
            2,
        )
        await asyncio.wait_for(started.wait(), 1)
        assert first["source"] == second["source"] == "action"
        assert first["background_expected"] and first["text"] == "Хорошо, оформляю."
        assert not second["background_expected"] and second["text"] == confirmation.BUSY
        for text in ("Нет", OTHER):
            assert (await bot.turn("s", text.encode()))["text"] == confirmation.BUSY
        assert len(bot.tasks) == 1 and bot.sessions["s"].pending is pending
        assert clinic.get_slots.await_count == 1
        assert tts.render.call_count == 1
        release.set()
        await finish(bot)
        body = {
            "doctor_id": "smirnova",
            "patient": "s",
            "start": ROW["start"],
            "idempotency_key": pending.idempotency_key,
        }
        clinic._request.assert_awaited_once_with("POST", "/appointments", json=body)
        session = bot.sessions["s"]
        offer_msg, result = [m for m in session.messages if m["kind"] == "background"]
        assert result["turn_id"] == first["turn_id"] and "14:00" in result["text"]
        assert offer_msg["audio_url"] != result["audio_url"]
        assert session.pending is None
        assert (await bot.turn("s", "да".encode()))["source"] == "clarify"
        assert not bot.tasks and clinic._request.await_count == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("old_first", [False, True])
def test_superseded_lookup(bot, old_first):
    async def scenario():
        gates = {"smirnova": asyncio.Event(), "ivanov": asyncio.Event()}

        async def lookup(doctor_id, day):
            await gates[doctor_id].wait()
            return [time(9, 30)]

        clinic.get_slots.side_effect = lookup
        await bot.turn("s", BOOK.encode())
        (old,) = bot.tasks
        reply = await bot.turn("s", OTHER.encode())
        (new,) = bot.tasks - {old}
        steps = [("smirnova", old), ("ivanov", new)]
        for doctor, task in steps if old_first else reversed(steps):
            gates[doctor].set()
            await asyncio.wait_for(task, 1)
        session = bot.sessions["s"]
        assert session.pending.doctor_id == "ivanov"
        assert [m["turn_id"] for m in session.messages if m["kind"] == "background"] == [
            reply["turn_id"]
        ]
        assert len(bot.background_audio) == 1
        clinic._request.assert_not_called()

    asyncio.run(scenario())


@pytest.mark.parametrize("result", [[], TimeoutError(), [time(9)]])
def test_no_stale_action_on_new_lookup(bot, result):
    async def scenario():
        await offer(bot)
        clinic.get_slots.side_effect = [result]
        if isinstance(result, list) and result:
            tts.render.side_effect = ValueError()
        await bot.turn("s", OTHER.encode())
        assert bot.sessions["s"].pending is None
        await finish(bot)
        assert (await bot.turn("s", "да".encode()))["source"] == "clarify"
        assert not bot.tasks
        clinic._request.assert_not_called()

    asyncio.run(scenario())


def test_early_yes_waiting_for_session_lock(bot, monkeypatch):
    async def scenario():
        prepared = asyncio.Event()
        background = bot._background

        async def signal_ready(*args):
            result = await background(*args)
            prepared.set()
            return result

        monkeypatch.setattr(bot, "_background", signal_ready)
        await bot.turn("s", BOOK.encode())
        session = bot.sessions["s"]
        # Сначала в очереди на публикацию стоит предложение, за ним уже принятое «да».
        async with session.lock:
            await asyncio.wait_for(prepared.wait(), 2)
            yes = asyncio.create_task(bot.turn("s", "да".encode()))
            await asyncio.sleep(0)
        await finish(bot)
        assert (await yes)["source"] == "clarify"
        assert session.messages[-2]["kind"] == "background"
        assert session.pending.phase == "ready"
        clinic._request.assert_not_called()

    asyncio.run(scenario())


def test_lost_response_reuses_key(bot):
    async def scenario():
        pending = await offer(bot)
        clinic._request.side_effect = [httpx.ReadTimeout("ответ потерян"), ROW]
        await bot.turn("s", "да".encode())
        await finish(bot)
        first, retry = clinic._request.await_args_list
        assert first == retry and first.args == ("POST", "/appointments")
        assert retry.kwargs["json"]["idempotency_key"] == pending.idempotency_key
        assert bot.sessions["s"].pending is None
        assert "Вы записаны" in bot.sessions["s"].messages[-1]["text"]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "result",
    [
        [],
        TimeoutError(),
        [{**ROW, "patient": "other"}],
        [{**ROW, "doctor_id": "ivanov"}],
        [{**ROW, "start": "2026-12-05T14:30"}],
    ],
)
def test_unknown_outcome_blocks_writes_and_allows_only_verification(bot, result):
    async def scenario():
        pending = await offer(bot)
        clinic._request.side_effect = [TimeoutError(), TimeoutError(), result, [ROW]]
        await bot.turn("s", "да".encode())
        await finish(bot)
        session = bot.sessions["s"]
        assert session.pending is pending and pending.phase == "uncertain"
        assert session.messages[-1]["error"] == "uncertain"
        for text in ("нет", OTHER):
            reply = await bot.turn("s", text.encode())
            assert reply["text"] == confirmation.UNKNOWN and not reply["background_expected"]
            assert session.pending is pending
        reply = await bot.turn("s", "да".encode())
        assert reply["text"] == confirmation.CHECK and reply["background_expected"]
        await finish(bot)
        first, retry, check, again = clinic._request.await_args_list
        assert first == retry and first.args == ("POST", "/appointments")
        assert check == again and check.args == ("GET", "/appointments")
        assert check.kwargs == {"params": {"patient": "s"}}
        assert session.pending is None and "запись найдена" in session.messages[-1]["text"]
        assert session.messages[-1]["turn_id"] == reply["turn_id"]

    asyncio.run(scenario())


def test_clinic_conflict_does_not_change_time(bot):
    async def scenario():
        await offer(bot)
        request = httpx.Request("POST", "http://clinic/appointments")
        clinic._request.side_effect = httpx.HTTPStatusError(
            "занято", request=request, response=httpx.Response(409)
        )
        await bot.turn("s", "да".encode())
        await finish(bot)
        assert bot.sessions["s"].messages[-1]["error"] == "busy"
        assert (await bot.turn("s", "да".encode()))["source"] == "clarify"
        assert clinic._request.await_count == clinic.get_slots.await_count == 1

    asyncio.run(scenario())


def test_audio_failure_after_creation_keeps_text_without_retry(bot):
    async def scenario():
        await offer(bot)
        tts.render.side_effect = RuntimeError()
        await bot.turn("s", "да".encode())
        await finish(bot)
        result = bot.sessions["s"].messages[-1]
        assert result["audio_error"] and "audio_url" not in result
        assert "Вы записаны" in result["text"] and "14:00" in result["text"]
        assert (await bot.turn("s", "да".encode()))["source"] == "clarify"
        assert not bot.tasks and clinic._request.await_count == 1

    asyncio.run(scenario())


def test_real_stand_replays_saved_appointment_after_lost_response(bot, monkeypatch):
    monkeypatch.setattr(server, "appointments", {})
    monkeypatch.setattr(server, "by_key", {})
    monkeypatch.setattr(server, "DELAY", 0)
    clinic.get_slots.return_value = [time(14, 30)]
    ids = []

    async def lose_first(method, path, *, json):
        assert (method, path) == ("POST", "/appointments")
        row = await server.create(server.AppointmentIn(**json))
        ids.append(row["id"])
        if len(ids) == 1:
            raise httpx.ReadTimeout("Ответ потерян после записи")
        return row

    async def scenario():
        clinic._request.side_effect = lose_first
        await bot.turn("s", BOOK.encode())
        await finish(bot)
        await bot.turn("s", "Да, записывайте.".encode())
        await finish(bot)
        (row,) = await server.list_appointments("s")
        assert row["start"] == "2026-12-05T14:30"
        assert ids == [row["id"], row["id"]]
        assert len(server.by_key) == 1 and clinic._request.await_count == 2
        assert bot.sessions["s"].pending is None

    asyncio.run(scenario())
