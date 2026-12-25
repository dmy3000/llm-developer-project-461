import asyncio
import json
from datetime import date, datetime, time
from unittest.mock import AsyncMock
from uuid import UUID

import httpx
import pytest

from stand.server import DOCTORS
from voice import clinic

DAY = date(2026, 12, 5)
START = datetime(2026, 12, 5, 14, 30)
RECORD = {"id": "a1", "patient": "s1", "doctor_id": "smirnova", "start": "2026-12-05T14:30"}


def test_clinic_http_contract(monkeypatch):
    requests = []

    def respond(request):
        requests.append(request)
        route = request.method, request.url.path
        if route == ("GET", "/doctors"):
            return httpx.Response(200, json=DOCTORS)
        if route == ("GET", "/slots"):
            assert dict(request.url.params) == {"doctor_id": "smirnova", "date": "2026-12-05"}
            return httpx.Response(200, json={**request.url.params, "free": [RECORD["start"]]})
        if route == ("GET", "/appointments"):
            assert dict(request.url.params) == {"patient": "s1"}
            return httpx.Response(200, json=[RECORD])
        if route == ("POST", "/appointments"):
            body = json.loads(request.content)
            assert UUID(body.pop("idempotency_key")).version == 4
            assert {**body, "id": "a1"} == RECORD
            return httpx.Response(201, json=RECORD)
        if route == ("PATCH", "/appointments/a1"):
            body = json.loads(request.content)
            assert body == {"start": "2026-12-05T15:00"}
            return httpx.Response(200, json={**RECORD, **body})
        assert route == ("DELETE", "/appointments/a1")
        return httpx.Response(200, json=RECORD)

    async def scenario():
        assert await clinic.get_doctors() == DOCTORS
        assert await clinic.get_slots("smirnova", DAY) == [time(14, 30)]
        assert await clinic.get_appointments("s1") == [RECORD]
        for _ in range(2):
            assert await clinic.create_appointment("s1", "smirnova", START) == RECORD
        assert requests[-1].content != requests[-2].content
        key = json.loads(requests[-1].content)["idempotency_key"]
        assert (
            await clinic.create_appointment("s1", "smirnova", START, idempotency_key=key) == RECORD
        )
        assert requests[-1].content == requests[-2].content
        with pytest.raises(ValueError):
            await clinic.create_appointment("s1", "smirnova", START, idempotency_key=" ")
        moved = await clinic.reschedule("a1", START.replace(hour=15, minute=0))
        assert moved["start"] == "2026-12-05T15:00"
        assert await clinic.cancel("a1") == RECORD
        assert len(requests) == 8

    client = httpx.AsyncClient
    monkeypatch.setattr(
        clinic.httpx,
        "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(respond), **kw),
    )
    asyncio.run(scenario())


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"free": None},
        {"date": "2026-12-06", "free": []},
        {"doctor_id": "ivanov", "free": []},
        {"free": ["2026-12-06T14:30"]},
        {"free": ["2026-12-05"]},
        {"free": [None]},
        {"free": "14:30"},
    ],
)
def test_invalid_schedule_is_not_an_empty_day(monkeypatch, data):
    response = {"doctor_id": "smirnova", "date": DAY.isoformat(), **data}
    monkeypatch.setattr(clinic, "_request", AsyncMock(return_value=response))
    with pytest.raises(ValueError):
        asyncio.run(clinic.get_slots("smirnova", DAY))


@pytest.mark.parametrize("doctors", [[], [{}], DOCTORS * 2])
def test_invalid_directory(monkeypatch, doctors):
    monkeypatch.setattr(clinic, "_request", AsyncMock(return_value=doctors))
    with pytest.raises(ValueError):
        asyncio.run(clinic.get_doctors())


def test_patient_and_input_boundaries(monkeypatch):
    request = AsyncMock(return_value=[RECORD])
    monkeypatch.setattr(clinic, "_request", request)
    with pytest.raises(ValueError):
        asyncio.run(clinic.get_appointments("s2"))
    request.reset_mock()
    with pytest.raises(ValueError):
        asyncio.run(clinic.cancel("../reset"))
    with pytest.raises(ValueError):
        asyncio.run(clinic.create_appointment(" ", "ivanov", START))
    with pytest.raises(ValueError):
        asyncio.run(clinic.reschedule("a1", START.replace(second=1)))
    request.assert_not_called()
