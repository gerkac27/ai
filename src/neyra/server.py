"""Сервер Нейры: стандартная библиотека Python, никаких фреймворков.

    python3 -m neyra.server --port 8000

Маршруты:
    GET  /                — интерфейс чата
    GET  /web/...         — статика интерфейса
    GET  /api/stats       — архитектура, метрики обучения, кривая лосса
    GET  /api/stream?msg= — поток ответа (SSE): метаданные, куски текста, done
    POST /api/chat        — тот же ответ одним json (без стриминга)
    GET  /api/health      — проверка живости
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from neyra.brain import ROOT, Neyra  # noqa: E402

WEB = os.path.join(ROOT, "web")
MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}

BRAIN: Neyra | None = None
STARTED = time.time()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "Neyra/1.0"

    # ------------------------------------------------------------------ утилиты
    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _file(self, path: str):
        try:
            with open(path, "rb") as f:
                body = f.read()
        except OSError:
            self._json({"error": "not found"}, 404)
            return
        ext = os.path.splitext(path)[1].lower()
        self._send(200, body, MIME.get(ext, "application/octet-stream"))

    def log_message(self, fmt, *args):
        if os.environ.get("NEYRA_QUIET"):
            return
        sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    # ------------------------------------------------------------------ GET
    def do_GET(self):
        u = urlparse(self.path)
        path = unquote(u.path)
        q = parse_qs(u.query)

        if path in ("/", "/index.html"):
            return self._file(os.path.join(WEB, "index.html"))
        if path.startswith("/web/"):
            rel = os.path.normpath(path[len("/web/"):]).lstrip("/")
            full = os.path.join(WEB, rel)
            if not full.startswith(WEB):
                return self._json({"error": "forbidden"}, 403)
            return self._file(full)
        if path == "/favicon.ico":
            return self._send(204, b"", "image/x-icon")
        if path == "/api/health":
            return self._json({"ok": True, "uptime": round(time.time() - STARTED, 1)})
        if path == "/api/stats":
            BRAIN.maybe_reload()
            return self._json(BRAIN.stats())
        if path == "/api/stream":
            msg = (q.get("msg") or [""])[0]
            return self._stream(msg)
        return self._json({"error": "not found"}, 404)

    # ------------------------------------------------------------------ POST
    def do_POST(self):
        u = urlparse(self.path)
        if u.path == "/api/stream":
            try:
                n = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                return self._json({"error": "bad json"}, 400)
            return self._stream(str(payload.get("msg", ""))[:2000])
        if u.path != "/api/chat":
            return self._json({"error": "not found"}, 404)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return self._json({"error": "bad json"}, 400)
        msg = str(payload.get("msg", ""))[:2000]
        BRAIN.maybe_reload()
        try:
            res = BRAIN.handle(msg)
        except Exception:
            traceback.print_exc()
            return self._json({"error": "internal"}, 500)
        return self._json(res)

    # ------------------------------------------------------------------ SSE
    def _stream(self, msg: str):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        def emit(obj) -> None:
            self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode())
            self.wfile.flush()

        BRAIN.maybe_reload()
        try:
            res = BRAIN.handle(msg, stream=True)
            if res.get("stream") and BRAIN.lm is not None:
                emit({"meta": {k: v for k, v in res.items()
                               if k not in ("reply", "prefix", "stream")}})
                if res.get("prefix"):
                    emit({"text": res["prefix"]})
                for chunk in BRAIN.generate_stream(msg):
                    self.wfile.write(f"data: {chunk}\n\n".encode())
                    self.wfile.flush()
            else:
                emit({"meta": {k: v for k, v in res.items() if k != "reply"}})
                text = res.get("reply", "")
                for i in range(0, len(text), 90):
                    emit({"text": text[i:i + 90]})
                emit({"done": True})
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception:
            traceback.print_exc()
            try:
                emit({"error": "Ошибка на сервере"})
            except Exception:
                pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    ap.add_argument("--host", default="0.0.0.0")
    a = ap.parse_args()

    from .console import ensure_data
    ensure_data(ROOT)          # корпус/словарь/классификатор достраиваем сами

    global BRAIN
    t0 = time.time()
    print("Нейра: загружаю токенизатор, модель, память, знания…", flush=True)
    BRAIN = Neyra(ROOT)
    s = BRAIN.stats()
    print(f"  языковая модель: {'да' if s['lm_ready'] else 'нет'} "
          f"({s['params']:,} параметров, шаг {s['steps']})")
    print(f"  словарь: {s['vocab']} токенов | знаний: {s['kb_docs']:,} фрагментов | "
          f"интентов: {s['intents']} | загрузка {time.time() - t0:.1f} c", flush=True)

    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    print(f"Нейра слушает http://{a.host}:{a.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nостановлено")
        srv.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
