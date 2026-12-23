"""Smoke голосового ассистента: свойства ходов по журналу и состоянию мока клиники.

    python tests/smoke.py              # все группы
    python tests/smoke.py заготовки    # одна группа

Ассистент и мок клиники уже запущены (make stand, make api). Распознавание
подменено провайдером fixture: расшифровки WAV-файлов из tests/fixtures лежат
в transcripts.json. Точный текст ответов LLM не проверяется, только свойства хода.

Каждый ход прогона сохраняется в tmp/artifacts: журнал, аудио ответа и фоновые
сообщения разговора, а сводка лежит в tmp/artifacts/report/summary.md. Автопроверка
выкладывает этот каталог в GitHub Actions архивом test-results.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
import uuid
from pathlib import Path

import httpx

API = os.environ.get("API_URL", "http://127.0.0.1:8000")
STAND = os.environ.get("STAND_URL", "http://127.0.0.1:8100")
FIXTURES = Path(__file__).resolve().parent / "fixtures"
# Раннер забирает только подкаталоги tmp/artifacts, файл в его корне не выгружается.
ARTIFACTS = Path(__file__).resolve().parent.parent / "tmp" / "artifacts"
WAIT_SECONDS = 40

RESULTS: list[tuple[str, str, bool, str]] = []
TURNS: list[dict] = []
SESSIONS: list[str] = []
current_group = ""
api = httpx.Client(base_url=API, timeout=120, trust_env=False)
stand = httpx.Client(base_url=STAND, timeout=30, trust_env=False)


def check(group: str, name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((group, name, bool(ok), detail))
    print(f"[{'ok ' if ok else 'FAIL'}] {group}/{name} {detail}".rstrip())
    return bool(ok)


def new_session() -> str:
    session_id = f"smoke-{uuid.uuid4().hex[:8]}"
    SESSIONS.append(session_id)
    return session_id


def save_audio(url: str, path: Path) -> None:
    try:
        response = api.get(url)
        if response.status_code == 200:
            path.write_bytes(response.content)
    except httpx.HTTPError:
        pass


def say(session_id: str, fixture: str) -> tuple[dict, dict]:
    """Реплика пациента: ответ POST /turns и журнал этого хода."""
    wav = (FIXTURES / fixture).read_bytes()
    reply = api.post("/turns", data={"session_id": session_id},
                     files={"audio": (fixture, wav, "audio/wav")})
    reply.raise_for_status()
    body = reply.json()
    log = api.get(f"/turns/{body['turn_id']}").json()

    number = len(TURNS) + 1
    folder = ARTIFACTS / "turns" / f"{number:03d}-{current_group}-{Path(fixture).stem}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "journal.json").write_text(json.dumps(log, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    save_audio(body.get("audio_url", "/"), folder / "reply.wav")
    TURNS.append({"number": number, "group": current_group, "session": session_id,
                  "fixture": fixture, "log": log})
    return body, log


def background(session_id: str, count: int) -> list[dict]:
    """Ждёт, пока в разговоре наберётся count фоновых сообщений."""
    deadline = time.time() + WAIT_SECONDS
    found: list[dict] = []
    while time.time() < deadline:
        messages = api.get(f"/sessions/{session_id}/messages").json()
        found = [m for m in messages if m.get("kind") == "background"]
        if len(found) >= count:
            return found
        time.sleep(0.3)
    return found


def appointments(session_id: str) -> list[dict]:
    return stand.get("/appointments", params={"patient": session_id}).json()


def spoken(text: str) -> bool:
    """Текст для синтеза без цифр и знаков, которые Piper читает неверно."""
    return re.search(r"[0-9₽%]", text) is None


def mentions(text: str, *variants: str) -> bool:
    lowered = text.lower()
    return any(v in lowered for v in variants)


def alive(client: httpx.Client) -> bool:
    try:
        return client.get("/health").status_code == 200
    except httpx.HTTPError:
        return False


def group_stand() -> None:
    group = "стенд"
    check(group, "мок клиники отвечает", stand.get("/health").status_code == 200)
    doctors = stand.get("/doctors").json()
    check(group, "врачи", len(doctors) == 4, f"{len(doctors)} врача")
    clinic = stand.get("/clinic").json()
    check(group, "дата клиники", clinic.get("today") == "2026-12-01",
          f"{clinic.get('today')}, проверки ждут 2026-12-01: мок запускается с CLINIC_TODAY "
          "из .env.example")
    up = alive(api)
    hint = "" if up else "ассистент не отвечает на /health, посмотрите лог make api"
    check(group, "ассистент отвечает", up, hint)


def group_turn() -> None:
    group = "ход"
    body, log = say(new_session(), "template_hours.wav")
    keys = {"turn_id", "session_id", "source", "text", "audio_url"}
    check(group, "ответ на реплику", keys <= body.keys(), ", ".join(sorted(keys - body.keys())))
    audio = api.get(body.get("audio_url", "/"))
    check(group, "аудио ответа это WAV", audio.status_code == 200 and audio.content[:4] == b"RIFF")
    fields = {"transcript", "source", "text", "tts_text", "llm_calls", "tts_calls", "latency_ms"}
    check(group, "журнал хода", fields <= log.keys(), ", ".join(sorted(fields - log.keys())))
    check(group, "расшифровка в журнале", log.get("transcript") == "Какой у клиники режим работы?",
          log.get("transcript", ""))
    check(group, "задержка по этапам", "asr" in log.get("latency_ms", {}) and
          "total" in log.get("latency_ms", {}), str(log.get("latency_ms")))


def group_templates() -> None:
    group = "заготовки"
    for fixture in ("template_price.wav", "template_hours.wav"):
        _, log = say(new_session(), fixture)
        name = fixture.removesuffix(".wav")
        check(group, f"{name} из заготовки", log.get("source") == "template",
              f"source={log.get('source')} score={log.get('score')}")
        check(group, f"{name} без LLM", log.get("llm_calls") == 0,
              f"llm_calls={log.get('llm_calls')}")
        check(group, f"{name} без синтеза", log.get("tts_calls") == 0,
              f"tts_calls={log.get('tts_calls')}")
    _, log = say(new_session(), "template_price.wav")
    check(group, "цена в тексте для синтеза словами", spoken(log.get("tts_text", "x1")),
          log.get("tts_text", ""))


def group_generated() -> None:
    group = "генерация"
    for fixture in ("generated_braces.wav", "generated_swelling.wav"):
        _, log = say(new_session(), fixture)
        name = fixture.removesuffix(".wav")
        check(group, f"{name} сгенерирован", log.get("source") == "generated",
              f"source={log.get('source')} score={log.get('score')}")
        check(group, f"{name} один вызов LLM", log.get("llm_calls") == 1,
              f"llm_calls={log.get('llm_calls')}")
        check(group, f"{name} синтез на лету", log.get("tts_calls") == 1,
              f"tts_calls={log.get('tts_calls')}")
        check(group, f"{name} ответ не пустой", len(log.get("text", "").strip()) > 0)
        check(group, f"{name} текст для синтеза без цифр", spoken(log.get("tts_text", "x1")),
              log.get("tts_text", "")[:80])


def group_background() -> None:
    group = "фон"
    session_id = new_session()
    started = time.time()
    _, log = say(session_id, "book_full.wav")
    answered = time.time() - started
    check(group, "запрос записи это действие", log.get("source") == "action",
          f"source={log.get('source')}")
    found = background(session_id, 1)
    check(group, "результат пришёл отдельным сообщением", len(found) >= 1)
    if found:
        waited = found[0]["at"] - started if "at" in found[0] else None
        check(group, "ответ раньше результата", waited is None or answered < waited,
              f"ответ {answered:.1f} с")
        text = found[0].get("text", "")
        check(group, "предложение называет врача", mentions(text, "смирнов"), text)
        check(group, "предложение называет дату и время",
              mentions(text, "5 декабря", "пятое декабря", "пятого декабря") and
              mentions(text, "14:30", "четырнадцать тридцать"), text)
    check(group, "без подтверждения записи нет", appointments(session_id) == [])

    session_id = new_session()
    say(session_id, "book_busy.wav")
    found = background(session_id, 1)
    text = found[0]["text"] if found else ""
    check(group, "на занятое время есть предложение", mentions(text, "иванов"), text)

    session_id = new_session()
    say(session_id, "book_sunday.wav")
    found = background(session_id, 1)
    text = found[0]["text"] if found else ""
    check(group, "на выходной день есть сообщение", len(found) >= 1, text)


def group_confirmation() -> None:
    group = "подтверждение"
    session_id = new_session()
    say(session_id, "book_full.wav")
    background(session_id, 1)
    _, log = say(session_id, "yes.wav")
    check(group, "«да» запускает запись", log.get("source") == "action",
          f"source={log.get('source')}")
    background(session_id, 2)
    records = appointments(session_id)
    check(group, "запись создана", len(records) == 1 and records[0]["doctor_id"] == "smirnova"
          and records[0]["start"] == "2026-12-05T14:30", str(records))
    say(session_id, "yes_again.wav")
    time.sleep(3)
    check(group, "повторное «да» не создаёт вторую запись", len(appointments(session_id)) == 1)

    session_id = new_session()
    say(session_id, "book_full.wav")
    background(session_id, 1)
    say(session_id, "yes.wav")
    say(session_id, "yes_again.wav")
    background(session_id, 2)
    time.sleep(3)
    check(group, "два «да» подряд дают одну запись", len(appointments(session_id)) == 1,
          str(appointments(session_id)))

    session_id = new_session()
    say(session_id, "book_busy.wav")
    background(session_id, 1)
    say(session_id, "yes.wav")
    background(session_id, 2)
    records = appointments(session_id)
    check(group, "запись на предложенное свободное время",
          len(records) == 1 and records[0]["doctor_id"] == "ivanov" and
          records[0]["start"] != "2026-12-07T10:00", str(records))

    session_id = new_session()
    say(session_id, "book_full.wav")
    background(session_id, 1)
    _, log = say(session_id, "unclear.wav")
    check(group, "неразборчивый ответ переспрашивает", log.get("source") == "clarify",
          f"source={log.get('source')} transcript={log.get('transcript')}")
    say(session_id, "no.wav")
    time.sleep(3)
    check(group, "«нет» не создаёт запись", appointments(session_id) == [])

    session_id = new_session()
    say(session_id, "book_sunday.wav")
    background(session_id, 1)
    _, log = say(session_id, "yes.wav")
    check(group, "на выходной нечего подтверждать", log.get("source") == "clarify",
          f"source={log.get('source')}")
    time.sleep(3)
    check(group, "на выходной запись не создана", appointments(session_id) == [])


def group_clarify() -> None:
    group = "уточнение"
    session_id = new_session()
    _, log = say(session_id, "book_no_doctor.wav")
    check(group, "без врача переспрашивает", log.get("source") == "clarify",
          f"source={log.get('source')}")
    _, log = say(session_id, "book_doctor.wav")
    check(group, "без даты переспрашивает", log.get("source") == "clarify",
          f"source={log.get('source')}")
    _, log = say(session_id, "bad_date.wav")
    check(group, "несуществующую дату переспрашивает", log.get("source") == "clarify",
          f"source={log.get('source')}")
    _, log = say(session_id, "good_date.wav")
    check(group, "после уточнений действие", log.get("source") == "action",
          f"source={log.get('source')}")
    found = background(session_id, 1)
    text = found[0]["text"] if found else ""
    check(group, "уточнённый врач в предложении", mentions(text, "кузнецов"), text)

    session_id = new_session()
    _, first = say(session_id, "book_no_doctor.wav")
    _, log = say(session_id, "unsure.wav")
    check(group, "повторный вопрос о враче звучит иначе",
          log.get("source") == "clarify" and log.get("text") != first.get("text"),
          f"source={log.get('source')} text={log.get('text')}")
    _, log = say(session_id, "toothache.wav")
    check(group, "боль без даты сразу ищет время", log.get("source") == "action",
          f"source={log.get('source')}")
    check(group, "по жалобе назван терапевт", mentions(log.get("text", ""), "терапевт"),
          log.get("text", ""))
    found = background(session_id, 1)
    text = found[0]["text"] if found else ""
    check(group, "при боли ближайшее время у терапевта",
          mentions(text, "смирнов") and re.search(r"(?<!\d)1 декабря", text) is not None, text)

    session_id = new_session()
    _, log = say(session_id, "book_cleaning.wav")
    check(group, "чистка без даты переспрашивает дату", log.get("source") == "clarify",
          f"source={log.get('source')}")
    check(group, "по жалобе назван гигиенист", mentions(log.get("text", ""), "гигиенист"),
          log.get("text", ""))
    _, log = say(session_id, "good_date.wav")
    check(group, "после даты по жалобе действие", log.get("source") == "action",
          f"source={log.get('source')}")
    found = background(session_id, 1)
    text = found[0]["text"] if found else ""
    check(group, "чистка ведёт к гигиенисту", mentions(text, "орлов"), text)



def group_change() -> None:
    group = "отмена и перенос"
    session_id = new_session()
    say(session_id, "book_full.wav")
    background(session_id, 1)
    say(session_id, "yes.wav")
    background(session_id, 2)
    _, log = say(session_id, "cancel.wav")
    check(group, "отмена это действие", log.get("source") == "action",
          f"source={log.get('source')}")
    background(session_id, 3)
    check(group, "без подтверждения запись на месте", len(appointments(session_id)) == 1)
    say(session_id, "yes.wav")
    background(session_id, 4)
    check(group, "после «да» запись отменена", appointments(session_id) == [])

    session_id = new_session()
    say(session_id, "book_full.wav")
    background(session_id, 1)
    say(session_id, "yes.wav")
    background(session_id, 2)
    before = [r["start"] for r in appointments(session_id)]
    _, log = say(session_id, "reschedule.wav")
    check(group, "перенос это действие", log.get("source") == "action",
          f"source={log.get('source')}")
    background(session_id, 3)
    check(group, "без подтверждения время прежнее",
          len(before) == 1 and [r["start"] for r in appointments(session_id)] == before,
          str(before))
    say(session_id, "yes.wav")
    background(session_id, 4)
    records = appointments(session_id)
    check(group, "после «да» запись перенесена на 10 декабря",
          len(records) == 1 and records[0]["start"].startswith("2026-12-10"), str(records))


GROUPS = {
    "стенд": group_stand,
    "ход": group_turn,
    "заготовки": group_templates,
    "генерация": group_generated,
    "фон": group_background,
    "подтверждение": group_confirmation,
    "уточнение": group_clarify,
    "отмена и перенос": group_change,
}


def save_sessions() -> None:
    """Фоновые сообщения каждого разговора: текст и аудио."""
    for session_id in SESSIONS:
        try:
            messages = api.get(f"/sessions/{session_id}/messages").json()
        except (httpx.HTTPError, ValueError):
            continue
        folder = ARTIFACTS / "sessions" / session_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "messages.json").write_text(json.dumps(messages, ensure_ascii=False, indent=1),
                                              encoding="utf-8")
        for index, message in enumerate(messages, 1):
            if message.get("kind") == "background" and message.get("audio_url"):
                save_audio(message["audio_url"], folder / f"{index:02d}-background.wav")


def cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def save_summary() -> None:
    lines = ["# Прогон smoke", "", "## Проверки", "", "| Группа | Проверка | Итог | Подробности |",
             "| --- | --- | --- | --- |"]
    lines += [f"| {g} | {cell(n)} | {'ok' if ok else 'FAIL'} | {cell(d)} |"
              for g, n, ok, d in RESULTS]
    turns_note = ("Каталог хода лежит в turns/ под тем же номером, в нём журнал и ответ в WAV. "
                  "Запрос это файл из tests/fixtures с тем же именем. "
                  "Фоновые сообщения разговора лежат в sessions/.")
    header = ("| № | Группа | Разговор | Расшифровка | Источник | Близость | Ответ | Для синтеза "
              "| LLM | Синтез | Всего, мс |")
    lines += ["", "## Ходы", "", turns_note, "", header,
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for turn in TURNS:
        log = turn["log"]
        lines.append(
            f"| {turn['number']} | {turn['group']} | {turn['session']} "
            f"| {cell(log.get('transcript', ''))} | {log.get('source', '')} "
            f"| {log.get('score', '')} | {cell(log.get('text', ''))} "
            f"| {cell(log.get('tts_text', ''))} | {log.get('llm_calls', '')} "
            f"| {log.get('tts_calls', '')} | {log.get('latency_ms', {}).get('total', '')} |")
    folder = ARTIFACTS / "report"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    global current_group
    wanted = sys.argv[1:] or list(GROUPS)
    shutil.rmtree(ARTIFACTS, ignore_errors=True)
    # Проверки записи бронируют одно и то же время, поэтому прогон начинается с чистого мока.
    stand.post("/reset")
    for name in wanted:
        current_group = name
        print(f"── {name}")
        try:
            GROUPS[name]()
        except Exception as error:  # noqa: BLE001 — упавшая группа не должна останавливать остальные
            check(name, "группа выполнилась", False, f"{type(error).__name__}: {error}")
    save_sessions()
    save_summary()
    failed = [r for r in RESULTS if not r[2]]
    print(f"\nПройдено {len(RESULTS) - len(failed)} из {len(RESULTS)}")
    print(f"Журналы, аудио и сводка прогона: {ARTIFACTS.relative_to(ARTIFACTS.parent.parent)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
