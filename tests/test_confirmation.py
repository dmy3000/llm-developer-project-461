import asyncio
from datetime import time
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import httpx
import pytest

from stand import server
from stand.server import DOCTORS
from voice import booking, clinic, confirmation, tts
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
        text: (text, b"cached") for text in (*booking.prompts(DOCTORS), *confirmation.FIXED)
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


@pytest.mark.parametrize(
    "change,followup",
    [
        ("Да, к Иванову", None),
        ("Да, в понедельник", None),
        ("да, лучше завтра", None),
        ("Хочу записаться", "Да, записывайте"),
        ("К Иванову", "Да"),
    ],
)
def test_correction_never_confirms_previous_offer(bot, change, followup):
    async def scenario():
        old = await offer(bot)
        gate = asyncio.Event()

        async def hold(*args):
            await gate.wait()
            return [time(10)]

        clinic.get_slots.side_effect = hold
        reply = await bot.turn("s", change.encode())
        if followup:
            await bot.turn("s", followup.encode())
        gate.set()
        await finish(bot)
        clinic._request.assert_not_called()
        session = bot.sessions["s"]
        if change == "Хочу записаться":
            assert reply["source"] == "clarify" and session.pending is None
            assert session.draft is not None
            clinic.get_slots.assert_awaited_once()
        else:
            assert reply["background_expected"] and session.draft is None
            assert old.idempotency_key != session.pending.idempotency_key
            assert session.pending.offer_turn_id == reply["turn_id"]
            assert session.pending.doctor_id == ("ivanov" if "Иванову" in change else "smirnova")
            assert session.pending.start.day == (
                7 if "понедельник" in change else 2 if "завтра" in change else 5
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("delay", [0, 2, 6])
def test_urgent_search_uses_first_slot_and_confirms_exactly_once(bot, delay):
    async def scenario():
        started, release = asyncio.Event(), asyncio.Event()

        async def lookup(doctor, day):
            started.set()
            await release.wait()
            assert doctor == "ivanov"
            return [] if day.day <= delay else [time(14), time(9, 30), time(10)]

        clinic.get_slots.side_effect = lookup
        reply = await asyncio.wait_for(
            bot.turn("s", "Хочу записаться, болит зуб мудрости в 14:00".encode()), 1
        )
        assert reply["source"] == "action" and "хирург" in reply["text"]
        await asyncio.wait_for(started.wait(), 1)
        assert (await bot.turn("s", "да".encode()))["source"] == "clarify"
        release.set()
        await finish(bot)
        assert [call.args[1].day for call in clinic.get_slots.await_args_list] == list(
            range(1, delay + 2)
        )
        session = bot.sessions["s"]
        offer = session.pending
        assert offer.doctor_id == "ivanov" and offer.start.day == delay + 1
        assert offer.start.time() == time(9, 30)
        assert session.messages[-1]["text"].startswith(offer.label)
        clinic._request.assert_not_called()
        row = dict(ROW, doctor_id="ivanov", start=offer.start.isoformat(timespec="minutes"))
        clinic._request.return_value = row
        yes = await bot.turn("s", "Да, записывайте.".encode())
        await finish(bot)
        assert session.messages[-1]["turn_id"] == yes["turn_id"]
        assert row["start"] == clinic._request.await_args.kwargs["json"]["start"]
        assert offer.label in session.messages[-1]["text"]
        await bot.turn("s", "да".encode())
        await finish(bot)
        assert clinic._request.await_count == 1 and session.pending is None

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", [False, True])
def test_search_stops_on_empty_week_or_error_and_accepts_explicit_day(bot, failure):
    async def scenario():
        answers = [[], TimeoutError()] if failure else [[] for _ in range(7)]
        clinic.get_slots.side_effect = [*answers, [time(12)]]
        await bot.turn("s", "Запишите меня, болит зуб".encode())
        await finish(bot)
        assert clinic.get_slots.await_count == len(answers)
        session = bot.sessions["s"]
        result = session.messages[-1]
        if failure:
            assert result["error"] == "schedule" and "Не удалось" in result["text"]
        else:
            assert "неделю" in result["text"] and "день" in result["text"]
        assert session.pending is None
        for line in ("Да", "Пока не знаю", "Зуб болит"):
            assert (await bot.turn("s", line.encode()))["source"] == "clarify"
            assert not bot.tasks
        assert clinic.get_slots.await_count == len(answers)
        await bot.turn("s", "На 14 декабря".encode())
        await finish(bot)
        assert session.pending.doctor_id == "smirnova" and session.pending.start.day == 14
        assert clinic.get_slots.await_count == len(answers) + 1
        clinic._request.assert_not_called()

    asyncio.run(scenario())


@pytest.mark.parametrize("finish_old_first", [True, False])
def test_urgent_search_is_superseded_before_next_day(bot, finish_old_first):
    async def scenario():
        first = asyncio.Event()
        gates = {1: asyncio.Event(), 10: asyncio.Event()}

        async def lookup(doctor, day):
            first.set()
            await gates[day.day].wait()
            return [] if day.day == 1 else [time(13)]

        clinic.get_slots.side_effect = lookup
        await bot.turn("s", "Запишите, ноет зуб".encode())
        await asyncio.wait_for(first.wait(), 1)
        (old,) = bot.tasks
        fresh = await bot.turn("s", "На 10 декабря".encode())
        (new,) = bot.tasks - {old}
        steps = [(1, old), (10, new)]
        for day, task in steps if finish_old_first else reversed(steps):
            gates[day].set()
            await asyncio.wait_for(task, 1)
        session = bot.sessions["s"]
        assert clinic.get_slots.await_count == 2
        assert session.pending.offer_turn_id == fresh["turn_id"] and session.pending.start.day == 10
        assert len([m for m in session.messages if m["kind"] == "background"]) == 1
        assert session.draft is session.search_id is None
        clinic._request.assert_not_called()

    asyncio.run(scenario())


def test_stop_during_collection_never_starts_search(bot):
    async def scenario():
        await bot.turn("s", "Хочу записаться".encode())
        await bot.turn("s", "Не записывайте к Иванову завтра".encode())
        assert bot.sessions["s"].draft is None
        assert (await bot.turn("s", "Да".encode()))["source"] == "clarify"
        clinic.get_slots.assert_not_called()
        clinic._request.assert_not_called()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "change,question,answer,doctor,start",
    [
        ("Да, на следующей неделе", booking.BAD_DATE, "10 декабря", "smirnova", "2026-12-10T14:00"),
        ("Да, в пять вечера", booking.ASK_TIME, "В 17:00", "smirnova", "2026-12-05T17:00"),
        (
            "Да, запишите на следующей неделе",
            booking.BAD_DATE,
            "10 декабря",
            "smirnova",
            "2026-12-10T14:00",
        ),
        (
            "Да, к Петренко",
            booking.list_doctors(DOCTORS),
            "К Иванову",
            "ivanov",
            "2026-12-05T14:00",
        ),
        ("Да, Петренко", booking.list_doctors(DOCTORS), "К Иванову", "ivanov", "2026-12-05T14:00"),
        ("Петренко", booking.list_doctors(DOCTORS), "К Иванову", "ivanov", "2026-12-05T14:00"),
        (
            "Да, к врачу Ким",
            booking.list_doctors(DOCTORS),
            "К Иванову",
            "ivanov",
            "2026-12-05T14:00",
        ),
    ],
)
def test_incomplete_change_requires_new_offer_and_consent(
    bot, change, question, answer, doctor, start
):
    async def scenario():
        old = await offer(bot)
        reply = await bot.turn("s", change.encode())
        await finish(bot)
        clinic._request.assert_not_called()
        assert (reply["source"], reply["text"]) == ("clarify", question)
        assert not reply["background_expected"] and bot.sessions["s"].pending is None
        await bot.turn("s", "Да".encode())
        await finish(bot)
        clinic._request.assert_not_called()
        clinic.get_slots.assert_awaited_once()

        clinic.get_slots.return_value = [time(9), time(14), time(17)]
        await bot.turn("s", answer.encode())
        await finish(bot)
        current = bot.sessions["s"].pending
        assert current.idempotency_key != old.idempotency_key
        assert (current.doctor_id, current.start.isoformat(timespec="minutes")) == (doctor, start)
        clinic._request.assert_not_called()
        clinic._request.return_value = dict(ROW, doctor_id=doctor, start=start)
        await bot.turn("s", "Да, записывайте".encode())
        await finish(bot)
        await bot.turn("s", "Да".encode())
        await finish(bot)
        clinic._request.assert_awaited_once_with(
            "POST",
            "/appointments",
            json=dict(
                patient="s", doctor_id=doctor, start=start, idempotency_key=current.idempotency_key
            ),
        )

    asyncio.run(scenario())


@pytest.mark.parametrize("line", ["Да, если получится", "Да, я ещё думаю", "Да, записывайте?"])
def test_qualified_yes_does_not_book(bot, line):
    async def scenario():
        await offer(bot)
        reply = await bot.turn("s", line.encode())
        await finish(bot)
        clinic._request.assert_not_called()
        assert reply["source"] == "clarify" and not reply["background_expected"]

    asyncio.run(scenario())


def test_unknown_doctor_correction_clears_the_offer(bot):
    async def scenario():
        await offer(bot)
        changed = await bot.turn("s", "Да, к Петрову".encode())
        assert changed["source"] == "clarify" and not changed["background_expected"]
        assert bot.sessions["s"].pending is None
        await bot.turn("s", "Да".encode())
        await finish(bot)
        clinic._request.assert_not_called()
        clinic.get_slots.assert_awaited_once()

    asyncio.run(scenario())
