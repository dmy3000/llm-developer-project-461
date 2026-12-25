"""Приёмка голосового ассистента на отдельном, заранее запущенном моке."""

import math
import os
import statistics
import time
from collections import defaultdict
from uuid import uuid4

import httpx
import yaml

from voice import config

WAIT_SECONDS = 40
SOURCES = {"template", "generated", "action", "clarify"}


def scenarios():
    items = yaml.safe_load((config.DATA / "scenarios.yaml").read_text(encoding="utf-8"))
    if not isinstance(items, list) or not items:
        raise ValueError("Нет сценариев")
    folder = (config.DATA / "scenarios").resolve()
    for item in items:
        if not item["name"] or not item["turns"]:
            raise ValueError("Пустой сценарий")
        for turn in item["turns"]:
            path = (folder / turn["audio"]).resolve()
            if path.parent != folder or path.suffix != ".wav" or turn["source"] not in SOURCES:
                raise ValueError(f"Неверная реплика {turn}")
            turn["wav"] = path.read_bytes()
    return items


def json_response(response):
    return response.raise_for_status().json()


def background(api, session, turn_id):
    deadline = time.monotonic() + WAIT_SECONDS
    while (remaining := deadline - time.monotonic()) > 0:
        messages = json_response(
            api.get(f"/sessions/{session}/messages", timeout=min(remaining, 5))
        )
        found = [
            msg for msg in messages if msg["kind"] == "background" and msg["turn_id"] == turn_id
        ]
        if found:
            if len(found) != 1 or any(k in found[0] for k in ("error", "audio_error")):
                raise ValueError(f"Ошибка фоновой задачи: {found}")
            return found[0]
        time.sleep(min(0.2, remaining))
    raise TimeoutError(f"Нет фонового сообщения для {turn_id}")


def measure(samples, timings, prefix=""):
    for stage, ms in timings.items():
        if type(ms) not in (int, float) or not math.isfinite(ms) or ms < 0:
            raise ValueError(f"Некорректная задержка {stage}")
        samples[prefix + stage].append(ms)
    return ", ".join(f"{key}={value:.2f}" for key, value in timings.items())


def run(api, stand, items):
    samples = defaultdict(list)
    tokens = []
    total = templates = mismatches = 0
    for item in items:
        session = f"scenario-{uuid4().hex}"
        print(f"\n{item['name']}")
        for turn in item["turns"]:
            reply = json_response(
                api.post(
                    "/turns",
                    data={"session_id": session},
                    files={"audio": (turn["audio"], turn["wav"], "audio/wav")},
                )
            )
            tid = reply["turn_id"]
            journal = json_response(api.get(f"/turns/{tid}"))
            if reply["session_id"] != session or journal["text"] != reply["text"]:
                raise ValueError("Ответ не соответствует журналу")
            source = journal["source"]
            if source not in SOURCES or source != reply["source"] or not journal["text"].strip():
                raise ValueError("Неверный журнал хода")
            expected = turn["source"]
            total += 1
            templates += source == "template"
            mismatches += source != expected
            if source == "generated":
                count = journal["llm_tokens"]
                if type(count) is not int or count <= 0:
                    raise ValueError("Нет счётчика токенов генерации")
                tokens.append(count)
                print(f"  Токены ответа: {count}")
            timings = journal["latency_ms"]
            if not {"asr", "route", "llm", "tts", "total"} <= timings.keys():
                raise ValueError("Неполный журнал задержек")
            ms = measure(samples, timings)
            status = "OK" if source == expected else "РАСХОЖДЕНИЕ"
            print(f"{turn['audio']} | {expected} → {source} | {status}")
            print(f"  ASR: {journal['transcript']} | score={journal['score']} | {ms} мс")
            print(f"  Ответ: {journal['text']}")
            if reply["background_expected"]:
                msg = background(api, session, tid)
                ms = measure(samples, msg["latency_ms"], "фон.")
                print(f"  Фон: {msg['text']} | {ms} мс")
            rows = json_response(stand.get("/appointments", params={"patient": session}))
            if any(row["patient"] != session for row in rows):
                raise ValueError("Чужая запись в расписании")
            print(f"  Записи: {[(r['id'], r['doctor_id'], r['start']) for r in rows]}")
    print(f"\nИсточники совпали: {total - mismatches}/{total}")
    print(f"Заготовки: {templates}/{total} ({templates / total:.2%})")
    for stage, values in samples.items():
        print(
            f"{stage} (n={len(values)}): медиана {statistics.median(values):.2f} мс, "
            f"максимум {max(values):.2f} мс"
        )
    mean = f"{statistics.mean(tokens):.2f}" if tokens else "нет генераций"
    print(f"Токены LLM на сгенерированный ответ (n={len(tokens)}): {mean}")


def main():
    items = scenarios()
    with (
        httpx.Client(
            base_url=os.getenv("API_URL", "http://127.0.0.1:8000"), timeout=90, trust_env=False
        ) as api,
        httpx.Client(base_url=config.STAND_URL, timeout=10, trust_env=False) as stand,
    ):
        if json_response(stand.get("/appointments")) != []:
            raise ValueError("Запустите отдельный чистый мок перед приёмкой")
        run(api, stand, items)


if __name__ == "__main__":
    main()
