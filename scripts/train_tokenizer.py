#!/usr/bin/env python3
"""Обучение собственного BPE-словаря Нейры."""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from neyra.console import setup_console  # noqa: E402

setup_console()
from neyra.tokenizer import BPETokenizer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus.txt")
    ap.add_argument("--out", default="weights/tokenizer.json")
    ap.add_argument("--vocab", type=int, default=3000)
    ap.add_argument("--sample", type=float, default=2.5, help="млн символов на обучение")
    a = ap.parse_args()

    text = open(a.corpus, encoding="utf-8").read()
    print(f"корпус: {len(text) / 1e6:.2f} млн символов")
    sample = text[: int(a.sample * 1_000_000)]

    t0 = time.time()
    tok = BPETokenizer()
    tok.train(sample, vocab_size=a.vocab)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tok.save(a.out)
    print(f"✓ словарь: {tok.vocab_size} токенов, мерджей {len(tok.merges)}, "
          f"{time.time() - t0:.1f} c → {a.out}")

    for probe in [
        "Привет! Как тебя зовут?",
        "Все счастливые семьи похожи друг на друга.",
        "Нейра учится говорить по-русски.",
    ]:
        ids = tok.encode(probe)
        print(f"  {len(probe):3d} симв → {len(ids):3d} токенов | "
              f"{' '.join(repr(tok.token_text(i)) for i in ids[:14])}…")

    n = len(tok.encode(text[:2_000_000]))
    print(f"✓ сжатие: {2_000_000 / n:.2f} символа на токен")
    return 0


if __name__ == "__main__":
    sys.exit(main())
