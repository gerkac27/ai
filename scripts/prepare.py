#!/usr/bin/env python3
"""Подготовка Нейры одной командой: корпус → словарь → классификатор → модель.

    python3 scripts/prepare.py               # дособрать всё, что нужно для запуска
    python3 scripts/prepare.py --minutes 60  # + обучить языковую модель 60 минут
    python3 scripts/prepare.py --vocab 6000  # словарь другого размера (нужно переобучение)

Скрипт идемпотентный: то, что уже готово, не переделывается.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from neyra.console import ensure_data, setup_console  # noqa: E402

setup_console()

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=0,
                    help="сколько минут учить языковую модель (0 — только если её нет)")
    ap.add_argument("--vocab", type=int, default=0, help="пересобрать словарь такого размера")
    ap.add_argument("--force-lm", action="store_true", help="переучить модель с нуля")
    a = ap.parse_args()

    if a.vocab:
        tok = os.path.join(ROOT, "weights", "tokenizer.json")
        if os.path.exists(tok):
            os.replace(tok, os.path.join(ROOT, "weights", "tokenizer_old.json"))
        import subprocess
        subprocess.check_call([sys.executable, os.path.join(ROOT, "scripts", "train_tokenizer.py"),
                               "--corpus", os.path.join(ROOT, "data", "corpus.txt"),
                               "--out", tok, "--vocab", str(a.vocab)])
        a.force_lm = True

    ensure_data(ROOT)

    lm = os.path.join(ROOT, "weights", "lm.npz")
    if a.force_lm or not os.path.exists(lm):
        minutes = a.minutes or 30
        print(f"→ языковой модели нет: учу {minutes:.0f} мин. Можно прервать Ctrl+C и "
              f"продолжить позже тем же скриптом.", flush=True)
        import subprocess
        subprocess.check_call([sys.executable, os.path.join(ROOT, "scripts", "train_lm.py"),
                               "--minutes", str(minutes), "--out", lm])
    elif a.minutes:
        import subprocess
        subprocess.check_call([sys.executable, os.path.join(ROOT, "scripts", "train_lm.py"),
                               "--resume", "--minutes", str(a.minutes), "--out", lm])

    print("\n✓ всё готово. Запуск:  python3 -m neyra.server --port 8000  "
          "(или run.sh / run.cmd) — и открой http://localhost:8000")
    return 0


if __name__ == "__main__":
    sys.exit(main())
