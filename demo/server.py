"""Стенд для проверки ассистента голосом: страница с микрофоном и прокси к ассистенту.

Запуск, когда подняты мок и ассистент (`make stand` и `make api`):

    make demo

Страница открывается на http://127.0.0.1:8300. Кнопка микрофона или пробел начинает
запись, второе нажатие отправляет её ассистенту. Браузер пишет webm, страница
перекодирует его в WAV 16 кГц моно, шлёт в POST /turns, проигрывает ответ и фоновые
сообщения разговора. Кнопка «Сбросить» очищает расписание мока и начинает новый разговор.

Запросы /api/* уходят ассистенту (ASSISTANT_URL, по умолчанию http://127.0.0.1:8000),
/stand/* уходят моку клиники (STAND_URL). Прокси держит всё на одном адресе, поэтому
браузеру не нужен CORS, а пути audio_url из ответов работают как есть. Зависимостей,
кроме стандартной библиотеки, нет. Режим ?auto=1 проигрывает готовые реплики из
каталога DEMO_FILES, им пользуется генератор ролика демонстрации.
"""

import os
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).with_name("index.html")
# План автопрогона и реплики для режима ?auto=1.
OUT = Path(os.environ.get("DEMO_FILES", Path(__file__).with_name("out")))
PORT = int(os.environ.get("DEMO_PORT", "8300"))
UPSTREAMS = {
    "/api/": os.environ.get("ASSISTANT_URL", "http://127.0.0.1:8000"),
    "/stand/": os.environ.get("STAND_URL", "http://127.0.0.1:8100"),
}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif path.startswith("/demo/"):
            self.demo_file(path.removeprefix("/demo/"))
        else:
            self.proxy()

    def do_POST(self) -> None:
        self.proxy()

    def proxy(self) -> None:
        prefix = next((p for p in UPSTREAMS if self.path.startswith(p)), None)
        if prefix is None:
            self.reply(404, b"not found", "text/plain")
            return
        base = UPSTREAMS[prefix]
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        url = base + "/" + self.path[len(prefix) :]
        request = urllib.request.Request(url, data=body, method=self.command)
        if self.headers.get("Content-Type"):
            request.add_header("Content-Type", self.headers["Content-Type"])
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                content_type = response.headers.get("Content-Type", "")
                self.reply(response.status, response.read(), content_type)
        except urllib.error.HTTPError as error:
            self.reply(error.code, error.read(), error.headers.get("Content-Type", ""))
        except urllib.error.URLError as error:
            message = f"{url}: {error.reason}".encode()
            self.reply(502, message, "text/plain; charset=utf-8")

    def demo_file(self, name: str) -> None:
        target = (OUT / name).resolve()
        if not target.is_relative_to(OUT.resolve()) or not target.is_file():
            self.reply(404, b"not found", "text/plain")
            return
        types = {".json": "application/json", ".wav": "audio/wav"}
        self.reply(
            200,
            target.read_bytes(),
            types.get(target.suffix, "application/octet-stream"),
        )

    def reply(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:
        if not self.path.startswith("/api/sessions/"):
            super().log_message(fmt, *args)


if __name__ == "__main__":
    print(f"Стенд демонстрации: http://127.0.0.1:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
