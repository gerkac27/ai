#!/usr/bin/env python3
"""Сборка обучающего корпуса для Нейры.

Качает открытый корпус русской литературы в txt (public domain) и приводит его
к чистому виду: UTF-8, нормальные пробелы, без дореформенной орфографии.

    python3 scripts/fetch_corpus.py            # скачать и собрать data/corpus.txt
    python3 scripts/fetch_corpus.py --src DIR  # взять уже распакованную копию

Корпус в git не коммитится (см. .gitignore) — он воспроизводится одной командой.
"""
from __future__ import annotations

import argparse
import os
import random
import re
import sys
import tarfile
import tempfile
import urllib.request

REPO = "victorvwier/russian_literature"
TARBALL = f"https://codeload.github.com/{REPO}/tar.gz/refs/heads/main"

OLD_ORTHO = set("ѣіѳѵЪъ")          # дореформенные буквы
MIN_ALPHA = 0.55                    # минимум букв в тексте книги
MAX_PER_BOOK = 420_000              # байт на книгу, чтобы гиганты не задавили корпус
TOTAL_TARGET = 9_000_000            # байт итогового корпуса

WS = re.compile(r"[ \t\u00a0]+")
BLANK = re.compile(r"\n{3,}")

# ── чистка от драматургии: пьесы дают модели имена героев вместо прозы
SPEAKER_LINE = re.compile(r"^[А-ЯЁ][А-ЯЁа-яё\-]{1,20}\.\s*$", re.M)
SPEAKER_INLINE = re.compile(r"^((?:[А-ЯЁ]{2,}[а-яё]*|[А-ЯЁ][а-яё]{2,}))\.\s+", re.M)
STAGE = re.compile(r"\([^()]{1,60}\)")
DRAMA_MARKERS = ("ДЕЙСТВУЮЩИЕ ЛИЦА", "Действующие лица", "ЯВЛЕНИЕ", "Явление",
                 "Комедия в", "Драма в", "Пьеса в", "в четырёх действиях",
                 "в пяти действиях", "в трёх действиях")
DIGITS_LINE = re.compile(r"^.*\d.*\d.*\d.*$", re.M)


def drama_score(text: str) -> int:
    """Насколько текст похож на пьесу: реплики «ИМЯ.» и служебные пометки."""
    speaker_lines = len(SPEAKER_INLINE.findall(text))
    marks = sum(text.count(m) for m in DRAMA_MARKERS)
    short_lines = sum(1 for ln in text.split("\n") if 0 < len(ln) < 60)
    lines = max(1, len(text.split("\n")))
    ratio = short_lines / lines
    score = 0
    if speaker_lines > 40 and ratio > 0.55:
        score += 2
    if marks >= 2:
        score += 2
    if speaker_lines > 120:
        score += 3
    return score


def strip_drama(text: str) -> str:
    """Убираем реплики-заголовки, ремарки в скобках и строки-комментарии."""
    text = STAGE.sub(" ", text)
    text = SPEAKER_LINE.sub("", text)
    text = SPEAKER_INLINE.sub("", text)
    keep = []
    for ln in text.split("\n"):
        ln = ln.strip()
        if not ln:
            keep.append("")
            continue
        digits = sum(ch.isdigit() for ch in ln)
        if digits and digits / len(ln) > 0.06:
            continue
        if re.search(r"\b(стр|изд|том|глава)\b\.", ln, re.I):
            continue
        keep.append(ln)
    return BLANK.sub("\n\n", "\n".join(keep)).strip()


def download(dest: str) -> str:
    tgz = os.path.join(dest, "lit.tar.gz")
    print(f"↓ {TARBALL}")
    urllib.request.urlretrieve(TARBALL, tgz)
    print(f"  {os.path.getsize(tgz) / 1e6:.1f} МБ скачано")
    with tarfile.open(tgz) as t:
        try:
            t.extractall(dest, filter="data")   # python 3.12+: безопасное извлечение
        except TypeError:
            t.extractall(dest)
    roots = [os.path.join(dest, d) for d in os.listdir(dest) if d.startswith("russian_literature")]
    return roots[0]


def read_text(path: str) -> str | None:
    raw = open(path, "rb").read()
    for enc in ("utf-8", "cp1251"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "ignore")


def clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = WS.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return BLANK.sub("\n\n", text).strip()


def good(text: str) -> bool:
    if len(text) < 2000:
        return False
    letters = sum(ch.isalpha() for ch in text)
    if letters / len(text) < MIN_ALPHA:
        return False
    old = sum(ch in OLD_ORTHO for ch in text) / max(letters, 1)
    return old < 0.004


def build(src: str, out: str) -> None:
    books_dir = os.path.join(src, "books")
    paths = [os.path.join(r, f) for r, _, fs in os.walk(books_dir) for f in fs]
    paths.sort()
    random.Random(7).shuffle(paths)

    chunks, total = [], 0
    kept = dropped = plays = 0
    for p in paths:
        text = read_text(p)
        if text is None:
            continue
        text = clean(text)
        if not good(text):
            dropped += 1
            continue
        if drama_score(text) >= 2:            # пьеса — не учим по ней прозу
            plays += 1
            continue
        text = strip_drama(text)
        if not good(text):
            dropped += 1
            continue
        text = text.encode("utf-8")[:MAX_PER_BOOK].decode("utf-8", "ignore")
        # отрезаем хвост на границе предложения
        cut = text.rfind(". ")
        if cut > len(text) * 0.7:
            text = text[: cut + 1]
        chunks.append(text)
        kept += 1
        total += len(text.encode("utf-8"))
        if total >= TOTAL_TARGET:
            break

    corpus = "\n\n".join(chunks) + "\n"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(corpus)
    print(f"✓ книг в корпусе: {kept} (пьес отброшено: {plays}, прочего: {dropped})")
    print(f"✓ {out}: {len(corpus) / 1e6:.2f} млн символов, "
          f"{len(corpus.encode()) / 1e6:.2f} МБ")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=None, help="уже распакованный корпус")
    ap.add_argument("--out", default="data/corpus.txt")
    a = ap.parse_args()

    if a.src:
        build(a.src, a.out)
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        root = download(tmp)
        build(root, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
