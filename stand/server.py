"""Мок расписания стоматологической клиники «Улыбка».

Отвечает с задержкой STAND_DELAY_MS, как настоящая медицинская информационная система.
Дата «сегодня» задаётся CLINIC_TODAY (ГГГГ-ММ-ДД), иначе берётся системная.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from datetime import date, datetime, time, timedelta

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

DELAY = int(os.environ.get("STAND_DELAY_MS", "1500")) / 1000
SLOT_MINUTES = 30

DOCTORS = [
    {"id": "smirnova", "name": "Анна Сергеевна Смирнова", "surname": "Смирнова",
     "specialty": "терапевт"},
    {"id": "ivanov", "name": "Пётр Олегович Иванов", "surname": "Иванов",
     "specialty": "хирург"},
    {"id": "kuznetsov", "name": "Дмитрий Андреевич Кузнецов", "surname": "Кузнецов",
     "specialty": "ортодонт"},
    {"id": "orlova", "name": "Мария Викторовна Орлова", "surname": "Орлова",
     "specialty": "гигиенист"},
]
DOCTOR_IDS = [d["id"] for d in DOCTORS]

# Будни с 9 до 20, суббота с 10 до 16, воскресенье выходной.
HOURS = {0: (9, 20), 1: (9, 20), 2: (9, 20), 3: (9, 20), 4: (9, 20), 5: (10, 16)}

app = FastAPI(title="Мок клиники «Улыбка»")
appointments: dict[str, dict] = {}
by_key: dict[str, str] = {}


def today() -> date:
    raw = os.environ.get("CLINIC_TODAY")
    return date.fromisoformat(raw) if raw else date.today()


def day_slots(doctor_id: str, day: date) -> list[datetime]:
    if day.weekday() not in HOURS:
        return []
    start, end = HOURS[day.weekday()]
    result = []
    current = datetime.combine(day, time(start))
    while current.hour < end:
        result.append(current)
        current += timedelta(minutes=SLOT_MINUTES)
    return result


def busy_by_schedule(doctor_id: str, slot: datetime) -> bool:
    # Часть слотов занята заранее, чтобы ассистенту было что предлагать взамен.
    index = DOCTOR_IDS.index(doctor_id)
    return (index + slot.day + slot.hour * 2 + slot.minute // 30) % 4 == 0


def is_free(doctor_id: str, slot: datetime) -> bool:
    if busy_by_schedule(doctor_id, slot):
        return False
    return not any(
        a["doctor_id"] == doctor_id and a["start"] == slot.isoformat(timespec="minutes")
        for a in appointments.values()
    )


class AppointmentIn(BaseModel):
    patient: str
    doctor_id: str
    start: str
    idempotency_key: str


class Reschedule(BaseModel):
    start: str


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/clinic")
async def clinic() -> dict:
    return {
        "name": "Стоматология «Улыбка»",
        "today": today().isoformat(),
        "hours": "по будням с 9 до 20, в субботу с 10 до 16, в воскресенье выходной",
    }


@app.get("/doctors")
async def doctors() -> list[dict]:
    return DOCTORS


@app.get("/slots")
async def slots(doctor_id: str, date: str) -> dict:
    await asyncio.sleep(DELAY)
    if doctor_id not in DOCTOR_IDS:
        raise HTTPException(404, "Нет такого врача")
    day = datetime.fromisoformat(date).date()
    free = [s.isoformat(timespec="minutes") for s in day_slots(doctor_id, day)
            if is_free(doctor_id, s)]
    return {"doctor_id": doctor_id, "date": day.isoformat(), "free": free}


@app.post("/appointments", status_code=201)
async def create(body: AppointmentIn) -> dict:
    await asyncio.sleep(DELAY)
    if body.idempotency_key in by_key:
        return appointments[by_key[body.idempotency_key]]
    slot = datetime.fromisoformat(body.start)
    if body.doctor_id not in DOCTOR_IDS:
        raise HTTPException(404, "Нет такого врача")
    if slot not in day_slots(body.doctor_id, slot.date()) or not is_free(body.doctor_id, slot):
        raise HTTPException(409, "Время занято")
    record = {"id": uuid.uuid4().hex[:8], "patient": body.patient, "doctor_id": body.doctor_id,
              "start": slot.isoformat(timespec="minutes")}
    appointments[record["id"]] = record
    by_key[body.idempotency_key] = record["id"]
    return record


@app.get("/appointments")
async def list_appointments(patient: str | None = None) -> list[dict]:
    return [a for a in appointments.values() if patient is None or a["patient"] == patient]


@app.patch("/appointments/{appointment_id}")
async def reschedule(appointment_id: str, body: Reschedule) -> dict:
    await asyncio.sleep(DELAY)
    record = appointments.get(appointment_id)
    if record is None:
        raise HTTPException(404, "Нет такой записи")
    slot = datetime.fromisoformat(body.start)
    if slot.isoformat(timespec="minutes") == record["start"]:
        return record
    if not is_free(record["doctor_id"], slot):
        raise HTTPException(409, "Время занято")
    record["start"] = slot.isoformat(timespec="minutes")
    return record


@app.delete("/appointments/{appointment_id}")
async def cancel(appointment_id: str) -> dict:
    await asyncio.sleep(DELAY)
    record = appointments.pop(appointment_id, None)
    if record is None:
        raise HTTPException(404, "Нет такой записи")
    return record


@app.post("/reset")
async def reset() -> dict:
    appointments.clear()
    by_key.clear()
    return {"status": "ok"}
