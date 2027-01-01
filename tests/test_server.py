#!/usr/bin/env python3
"""Смоук-тест HTTP-сервера Нейры: поднимает его на свободном порту и проверяет API.

    python3 tests/test_server.py
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def get(url: str) -> str:
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read().decode("utf-8", "replace")


def main() -> int:
    port = free_port()
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"), OPENBLAS_NUM_THREADS="1")
    proc = subprocess.Popen(
        [sys.executable, "-m", "neyra.server", "--port", str(port)],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    ok = True
    try:
        for _ in range(120):
            try:
                if json.loads(get(base + "/api/health"))["ok"]:
                    break
            except Exception:
                time.sleep(0.5)
        else:
            print("✗ сервер не поднялся")
            return 1
        print("  ✓ /api/health")

        page = get(base + "/")
        assert "Нейра" in page and "<html" in page.lower()
        print("  ✓ GET / отдаёт интерфейс")

        styles = get(base + "/web/style.css")
        assert "--accent" in styles
        print("  ✓ GET /web/style.css")

        stats = json.loads(get(base + "/api/stats"))
        assert stats["params"] > 0 and stats["vocab"] >= 6000, stats
        print(f"  ✓ /api/stats: {stats['params']:,} параметров, "
              f"{stats['kb_docs']:,} фрагментов знаний")

        r = post(base + "/api/chat", {"msg": "сколько будет 12*12"})
        assert "144" in r["reply"], r
        print("  ✓ /api/chat (математика)")

        r = post(base + "/api/chat", {"msg": "что такое токен"})
        assert r["source"] == "знания", r
        print("  ✓ /api/chat (знания)")

        r = post(base + "/api/chat", {"msg": "сделай дз: реши уравнение 2x + 5 = 15"})
        assert r["intent"] == "homework" and "x = 5" in r["reply"], r
        print("  ✓ /api/chat (домашка: уравнение)")

        # SSE: читаем несколько событий
        req = urllib.request.Request(
            base + "/api/stream", data=json.dumps({"msg": "привет"}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=120) as resp:
            head = resp.read(400).decode("utf-8", "replace")
        assert "data:" in head and '"meta"' in head, head
        print("  ✓ /api/stream (SSE)")

        bad = post(base + "/api/chat", {"msg": ""})
        assert bad["intent"] == "empty", bad
        print("  ✓ пустой запрос обработан")
    except AssertionError as e:
        ok = False
        print(f"  ✗ {e}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"  ✗ {type(e).__name__}: {e}")
    finally:
        proc.terminate()
        try:
            out = proc.communicate(timeout=10)[0].decode("utf-8", "replace")
        except subprocess.TimeoutExpired:
            proc.kill()
            out = ""
        if not ok:
            print("--- лог сервера ---")
            print(out[-2000:])

    print("\nИтого:", "всё работает" if ok else "есть проблемы")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
