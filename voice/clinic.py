"""Асинхронный клиент учебной клиники."""

import re
from datetime import date, datetime, time
from uuid import uuid4

import httpx

from voice import config


async def _request(method: str, path: str, **kwargs):
    async with httpx.AsyncClient(base_url=config.STAND_URL, timeout=10, trust_env=False) as client:
        response = await client.request(method, path, **kwargs)
        response.raise_for_status()
        return response.json()


def _fields(data: object, *fields: str) -> bool:
    return isinstance(data, dict) and all(
        isinstance(data.get(key), str) and data[key].strip() for key in fields
    )


async def get_facts() -> dict[str, str]:
    data = await _request("GET", "/clinic")
    fields = ("name", "today", "hours")
    if not _fields(data, *fields):
        raise ValueError("Клиника не передала название, дату или часы работы")
    date.fromisoformat(data["today"])
    return {key: data[key] for key in fields}


async def get_doctors() -> list[dict[str, str]]:
    doctors = await _request("GET", "/doctors")
    if (
        not isinstance(doctors, list)
        or not doctors
        or not all(_fields(d, "id", "name", "surname", "specialty") for d in doctors)
    ):
        raise ValueError("Некорректный справочник врачей")
    if len({d["id"] for d in doctors}) != len(doctors):
        raise ValueError("Повтор идентификатора врача")
    return doctors


async def get_slots(doctor_id: str, day: date) -> list[time]:
    query = {"doctor_id": doctor_id, "date": day.isoformat()}
    data = await _request("GET", "/slots", params=query)
    if (
        not isinstance(data, dict)
        or any(data.get(k) != v for k, v in query.items())
        or not isinstance(data.get("free"), list)
    ):
        raise ValueError("Расписание не соответствует запросу")
    free = []
    for raw in data["free"]:
        if not isinstance(raw, str):
            raise ValueError("Некорректное время приёма")
        slot = datetime.fromisoformat(raw)
        if slot.date() != day or slot.tzinfo or raw != slot.isoformat(timespec="minutes"):
            raise ValueError("Неверная дата или формат времени приёма")
        free.append(slot.time())
    return free


def _record(data: dict) -> dict:
    if not _fields(data, "id", "patient", "doctor_id", "start"):
        raise ValueError("Некорректная запись клиники")
    datetime.fromisoformat(data["start"])
    return data


async def get_appointments(session_id: str) -> list[dict]:
    if not session_id.strip():
        raise ValueError("Не указан пациент")
    rows = await _request("GET", "/appointments", params={"patient": session_id})
    if not isinstance(rows, list) or any(_record(row)["patient"] != session_id for row in rows):
        raise ValueError("Неверный список записей пациента")
    return rows


def _start(value: datetime) -> str:
    if value.tzinfo or value.second or value.microsecond:
        raise ValueError("Ожидается местное время с точностью до минуты")
    return value.isoformat(timespec="minutes")


async def create_appointment(
    session_id: str, doctor_id: str, start: datetime, *, idempotency_key: str | None = None
) -> dict:
    if idempotency_key is None:
        idempotency_key = uuid4().hex
    elif not isinstance(idempotency_key, str) or not idempotency_key.strip():
        raise ValueError("Не указан ключ идемпотентности")
    if not session_id.strip() or not doctor_id.strip():
        raise ValueError("Не указан пациент или врач")
    body = {"patient": session_id, "doctor_id": doctor_id, "start": _start(start)}
    data = _record(
        await _request("POST", "/appointments", json={**body, "idempotency_key": idempotency_key})
    )
    if any(data[k] != v for k, v in body.items()):
        raise ValueError("Созданная запись не соответствует запросу")
    return data


def _path(appointment_id: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", appointment_id):
        raise ValueError("Некорректный идентификатор записи")
    return f"/appointments/{appointment_id}"


async def reschedule(appointment_id: str, start: datetime) -> dict:
    body = {"start": _start(start)}
    data = _record(await _request("PATCH", _path(appointment_id), json=body))
    if data["id"] != appointment_id or data["start"] != body["start"]:
        raise ValueError("Перенос не соответствует запросу")
    return data


async def cancel(appointment_id: str) -> dict:
    data = _record(await _request("DELETE", _path(appointment_id)))
    if data["id"] != appointment_id:
        raise ValueError("Отмена не соответствует запросу")
    return data
