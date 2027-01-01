"""Мелочи для нормальной работы в консоли Windows и Linux.

На Windows стандартный вывод часто в cp866/cp1251 — от русского текста, стрелок
и рамок скрипт падает с UnicodeEncodeError. Здесь мы принудительно включаем UTF-8.
"""
from __future__ import annotations

import os
import sys

IS_WINDOWS = os.name == "nt"


def setup_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if IS_WINDOWS:
        # цвета и юникод-рамки в старых консолях лучше не включать
        os.environ.setdefault("PYTHONUTF8", "1")


def ensure_data(root: str, corpus: str | None = None, tokenizer: str | None = None,
                intent: str | None = None, verbose: bool = True) -> None:
    """Достроить то, чего не хватает: корпус, словарь, классификатор.

    Корпус и веса не лежат в git (это данные), поэтому свежий клон без этого шага
    падает на первом же запуске обучения — как было на Windows.
    """
    import subprocess

    scripts = os.path.join(root, "scripts")
    corpus = corpus or os.path.join(root, "data", "corpus.txt")
    tokenizer = tokenizer or os.path.join(root, "weights", "tokenizer.json")
    intent = intent or os.path.join(root, "weights", "intent.npz")

    def run(script: str, args: list[str]) -> None:
        cmd = [sys.executable, os.path.join(scripts, script)] + args
        if verbose:
            print(f"→ {' '.join([os.path.basename(cmd[0])] + cmd[1:])}", flush=True)
        subprocess.check_call(cmd)

    if not os.path.exists(corpus):
        if verbose:
            print("Корпуса нет — собираю (это займёт ~10 секунд)…", flush=True)
        run("fetch_corpus.py", ["--out", corpus])
    if not os.path.exists(tokenizer):
        if verbose:
            print("Словаря нет — обучаю токенизатор…", flush=True)
        run("train_tokenizer.py", ["--corpus", corpus, "--out", tokenizer])
    if not os.path.exists(intent):
        if verbose:
            print("Классификатора намерений нет — обучаю…", flush=True)
        run("train_intent.py", ["--out", intent])
