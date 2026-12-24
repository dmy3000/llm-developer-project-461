"""Сведения о клинике для системного сообщения."""

from datetime import date

import httpx

from voice import config


async def get_facts() -> dict[str, str]:
    async with httpx.AsyncClient(base_url=config.STAND_URL, timeout=10, trust_env=False) as client:
        response = await client.get("/clinic")
        response.raise_for_status()
        data = response.json()

    fields = ("name", "today", "hours")
    if not isinstance(data, dict) or not all(
        isinstance(data.get(key), str) and data[key].strip() for key in fields
    ):
        raise ValueError("Клиника не передала название, дату или часы работы")
    date.fromisoformat(data["today"])
    return {key: data[key] for key in fields}
