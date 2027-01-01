#!/usr/bin/env python3
"""Чат с Нейрой в терминале (без браузера).

    python3 cli.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from neyra.brain import Neyra  # noqa: E402


def main() -> None:
    print("Нейра: загружаюсь…")
    n = Neyra()
    s = n.stats()
    print(f"Нейра на связи. Параметров: {s['params']:,}, знаний: {s['kb_docs']:,}. "
          f"Выход — Ctrl+D или «пока».\n")
    while True:
        try:
            q = input("ты → ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nНейра → до встречи!")
            return
        if not q:
            continue
        r = n.handle(q)
        print(f"Нейра → {r['reply']}")
        print(f"        [{r['source']} · {r['intent']} · {r['ms']} мс]\n")


if __name__ == "__main__":
    main()
