"""Изменение только предложенной записи текущего пациента."""

import asyncio
from datetime import date, time
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from stand.server import DOCTORS
from voice import booking, clinic, confirmation, tts
from voice.assistant import Assistant, Templates

CANCEL = "Отмените, пожалуйста, мою запись."
MOVE = "Перенесите мою запись на 10 декабря."
YES = "Да, записывайте."
ROW = dict(id="last", patient="s", doctor_id="smirnova", start="2026-12-05T14:30")
OTHER = dict(ROW, id="first", doctor_id="ivanov", start="2026-12-12T10:00")
MOVED = dict(ROW, start="2026-12-10T09:30")


@pytest.fixture
def bot(monkeypatch):
    monkeypatch.setattr(
        clinic, "get_slots", AsyncMock(return_value=[time(15), time(9, 30), time(11)])
    )
    monkeypatch.setattr(clinic, "get_appointments", AsyncMock(return_value=[OTHER, ROW]))
    monkeypatch.setattr(clinic, "_request", AsyncMock(return_value=MOVED))
    monkeypatch.setattr(tts, "render", Mock(side_effect=lambda text: (text, b"wav")))
    templates = Mock(spec=Templates)
    templates.fixed = {t: (t, b"cached") for t in (*booking.prompts(DOCTORS), *confirmation.FIXED)}
    return Assistant(Mock(transcribe=bytes.decode), {"today": "2026-12-01"}, templates, DOCTORS)


async def say(bot, line, sid="s"):
    result = await bot.turn(sid, line.encode())
    await asyncio.wait_for(asyncio.gather(*bot.tasks), 2)
    return result


@pytest.mark.parametrize(
    "line,verb,question", [(CANCEL, "DELETE", "Отменить"), (MOVE, "PATCH", "Перенести")]
)
def test_last_record_confirm_once(bot, line, verb, question):
    async def scenario():
        reply = await say(bot, line)
        assert reply["source"] == "action" and reply["background_expected"]
        session = bot.sessions["s"]
        offer = session.messages[-1]
        assert offer["turn_id"] == reply["turn_id"] and offer["audio_url"]
        assert question in offer["text"] and "Смирнова" in offer["text"]
        assert ("5 декабря в 14:30" if line == CANCEL else "10 декабря в 09:30") in offer["text"]
        clinic.get_appointments.assert_awaited_once_with("s")
        if line == CANCEL:
            clinic.get_slots.assert_not_called()
            clinic._request.return_value = ROW
        else:
            clinic.get_slots.assert_awaited_once_with("smirnova", date(2026, 12, 10))
        assert (await say(bot, "The"))["source"] == "clarify"
        assert (await say(bot, YES, "other"))["source"] == "clarify"
        clinic._request.assert_not_called()
        first, second = await asyncio.gather(
            bot.turn("s", YES.encode()), bot.turn("s", "Да".encode())
        )
        await asyncio.gather(*bot.tasks)
        assert first["background_expected"] and not second["background_expected"]
        assert session.pending is None and "error" not in session.messages[-1]
        await say(bot, YES)
        extra = {} if line == CANCEL else {"json": {"start": MOVED["start"]}}
        clinic._request.assert_awaited_once_with(verb, "/appointments/last", **extra)

    asyncio.run(scenario())


@pytest.mark.parametrize("line", [MOVE, CANCEL])
def test_change_refusal_and_no_record(bot, line):
    async def scenario():
        await say(bot, line)
        await say(bot, "Нет")
        await say(bot, YES)
        clinic.get_appointments.return_value = []
        await say(bot, line)
        assert "не наш" in bot.sessions["s"].messages[-1]["text"].lower()
        await say(bot, YES)
        clinic._request.assert_not_called()

    asyncio.run(scenario())


def test_move_draft_and_correction(bot):
    async def scenario():
        for text in ["Перенесите запись в 14:30", "На 32 декабря", "Да"]:
            assert (await say(bot, text))["source"] == "clarify"
        clinic.get_appointments.assert_not_called()
        await say(bot, "На 10 декабря")
        session = bot.sessions["s"]
        assert "10 декабря в 15:00" in session.messages[-1]["text"]
        await say(bot, "Да, в 11 часов")
        assert "10 декабря в 11:00" in session.messages[-1]["text"]
        clinic._request.assert_not_called()
        clinic._request.return_value = dict(ROW, start="2026-12-10T11:00")
        await say(bot, "Да, перенесите")
        clinic._request.assert_awaited_once_with(
            "PATCH", "/appointments/last", json={"start": "2026-12-10T11:00"}
        )

    asyncio.run(scenario())


@pytest.mark.parametrize("line", [MOVE, CANCEL])
@pytest.mark.parametrize(
    "stale",
    [
        dict(ROW, start="2026-12-05T15:00"),
        dict(ROW, patient="other"),
        dict(ROW, doctor_id="ivanov"),
    ],
)
def test_stale_offer_rejected(bot, line, stale):
    async def scenario():
        await say(bot, line)
        clinic.get_appointments.return_value = [OTHER, stale]
        await say(bot, "Да")
        clinic._request.assert_not_called()
        assert bot.sessions["s"].pending is None

    asyncio.run(scenario())


@pytest.mark.parametrize("line", [MOVE, CANCEL])
def test_lost_response_then_retry_reads_only(bot, line):
    async def scenario():
        await say(bot, line)
        clinic.get_appointments.side_effect = [
            [ROW],
            httpx.ReadTimeout("GET"),
            [OTHER] if line == CANCEL else [OTHER, MOVED],
        ]
        clinic._request.side_effect = httpx.ReadTimeout("lost")
        await say(bot, YES)
        session = bot.sessions["s"]
        assert session.pending.phase == "uncertain"
        assert clinic._request.await_count == 1
        await say(bot, YES)
        assert session.pending is None and "error" not in session.messages[-1]
        assert ("отменена" if line == CANCEL else "перенесена") in session.messages[-1]["text"]
        clinic._request.assert_awaited_once()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "line,status,ok", [(CANCEL, 404, True), (MOVE, 404, False), (MOVE, 409, False)]
)
def test_change_http_status(bot, line, status, ok):
    async def scenario():
        await say(bot, line)
        clinic._request.side_effect = httpx.HTTPStatusError(
            "status", request=httpx.Request("GET", "http://test"), response=httpx.Response(status)
        )
        await say(bot, YES)
        session = bot.sessions["s"]
        result = session.messages[-1]
        assert ("error" not in result) == ok
        assert ("отменена" in result["text"]) == ok
        assert session.pending is None
        await say(bot, YES)
        clinic._request.assert_awaited_once()

    asyncio.run(scenario())


@pytest.mark.parametrize("finish_first", [False, True])
def test_superseded_change_and_early_yes(bot, finish_first):
    async def scenario():
        gate = asyncio.Event()

        async def hold(*args):
            await gate.wait()
            return [ROW]

        clinic.get_appointments.side_effect = hold
        await bot.turn("s", CANCEL.encode())
        old = list(bot.tasks)
        await bot.turn("s", YES.encode())
        if finish_first:
            gate.set()
            await asyncio.gather(*old)
        newer = await bot.turn("s", MOVE.encode())
        gate.set()
        await asyncio.gather(*bot.tasks)
        pending = bot.sessions["s"].pending
        assert pending.offer_turn_id == newer["turn_id"] and pending.kind == "reschedule"
        clinic._request.assert_not_called()

    asyncio.run(scenario())


def test_repeated_cancel_consent_does_not_target_older_appointment(bot):
    async def scenario():
        clinic._request.return_value = ROW
        await say(bot, CANCEL)
        await say(bot, "Да, отмените")
        clinic.get_appointments.return_value = [OTHER]
        repeat = await say(bot, "Да, отмените")
        assert not repeat["background_expected"] and bot.sessions["s"].pending is None
        await say(bot, YES)
        clinic._request.assert_awaited_once_with("DELETE", "/appointments/last")

    asyncio.run(scenario())


@pytest.mark.parametrize("line,stop", [(MOVE, "Не переносите"), (CANCEL, "Не отменяйте")])
def test_explicit_stop_discards_proposal(bot, line, stop):
    async def scenario():
        await say(bot, line)
        assert (await say(bot, stop))["text"] == confirmation.KEEP
        await say(bot, YES)
        clinic._request.assert_not_called()

    asyncio.run(scenario())


@pytest.mark.parametrize("line", [MOVE, CANCEL])
def test_silent_offer_cannot_be_confirmed(bot, line):
    async def scenario():
        tts.render.side_effect = RuntimeError("Piper")
        await say(bot, line)
        session = bot.sessions["s"]
        assert session.pending is None and session.messages[-1]["audio_error"]
        await say(bot, YES)
        clinic._request.assert_not_called()

    asyncio.run(scenario())


def test_empty_day_then_new_day_keeps_move(bot):
    async def scenario():
        clinic.get_slots.side_effect = [[], [time(11)]]
        await say(bot, MOVE)
        assert bot.sessions["s"].messages[-1]["text"] == booking.NO_DAY
        await say(bot, "Да")
        await say(bot, "На 11 декабря")
        current = bot.sessions["s"].pending
        assert current.kind == "reschedule" and current.appointment_id == ROW["id"]
        assert current.start.day == 11 and current.start.hour == 11
        clinic._request.assert_not_called()

    asyncio.run(scenario())


def test_another_appointment_at_target_time_is_not_proof(bot):
    async def scenario():
        await say(bot, MOVE)
        clinic.get_appointments.side_effect = [[ROW], [ROW, dict(MOVED, id="different")], [MOVED]]
        clinic._request.side_effect = httpx.ReadTimeout("lost")
        await say(bot, YES)
        assert bot.sessions["s"].pending.phase == "uncertain"
        await say(bot, YES)
        assert bot.sessions["s"].pending is None
        clinic._request.assert_awaited_once()

    asyncio.run(scenario())
