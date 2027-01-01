#!/usr/bin/env python3
"""Обучение классификатора намерений Нейры."""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from neyra.console import setup_console  # noqa: E402

setup_console()
from neyra.intent import IntentModel  # noqa: E402
from neyra.intent_data import DATA  # noqa: E402

# контрольные фразы, которых нет в разметке — честная проверка обобщения
PROBE = [
    ("привет, нейра", "greeting"), ("здорово, дружище", "greeting"),
    ("ну всё, я спать, спокойной ночи", "farewell"),
    ("спасибо тебе огромное за всё", "thanks"),
    ("как тебя вообще зовут", "who_are_you"),
    ("как у тебя сегодня настроение", "how_are_you"),
    ("что входит в твои умения", "capabilities"),
    ("сколько параметров в твоей модели", "about_training"),
    ("сколько будет 44 умножить на 3", "math"),
    ("скажи, который сейчас час", "timedate"),
    ("придумай мне историю про дракона", "generate"),
    ("что такое градиентный спуск", "knowledge"),
    ("запомни, что я люблю горы", "memory_store"),
    ("что ты успела обо мне запомнить", "memory_recall"),
    ("ты просто умница", "praise"),
    ("ты вообще не понимаешь меня", "insult"),
    ("порадуй меня анекдотом", "joke"),
    ("подскажи, что мне делать", "help_me"),
    ("да, именно так", "yes"), ("нет, не хочу", "no"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="weights/intent.npz")
    ap.add_argument("--epochs", type=int, default=900)
    ap.add_argument("--lr", type=float, default=3e-3)
    a = ap.parse_args()

    # чуть-чуть валидации: 12% примеров держим отдельно
    rng = random.Random(42)
    train, held = {}, {}
    for cls, items in DATA.items():
        items = items[:]
        rng.shuffle(items)
        k = max(2, int(len(items) * 0.12))
        held[cls], train[cls] = items[:k], items[k:]

    model = IntentModel(seed=3)
    print(f"классов: {len(model.classes)}, примеров: {sum(len(v) for v in train.values())}")
    model.train(train, epochs=a.epochs, lr=a.lr)

    ok = sum(model.predict(s)[0] == c for c, lst in held.items() for s in lst)
    tot = sum(len(lst) for lst in held.values())
    print(f"✓ отложенная выборка: {ok}/{tot} = {ok / tot * 100:.1f}%")

    good = sum(model.predict(s)[0] == c for s, c in PROBE)
    print(f"✓ ручные контрольные фразы: {good}/{len(PROBE)} = {good / len(PROBE) * 100:.1f}%")
    for s, c in PROBE:
        pred, conf, _ = model.predict(s)
        mark = " " if pred == c else "✗"
        print(f"  {mark} «{s}» → {pred} ({conf:.2f}), ждали {c}")

    model.save(a.out)
    print(f"✓ сохранено: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
