#!/usr/bin/env python3
"""Проверка работоспособности Нейры: тесты без внешних фреймворков.

    python3 tests/run_tests.py
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402

from neyra.homework import (check_essay, looks_like_homework, solve_equation,  # noqa: E402
                            solve_homework)
from neyra.intent import IntentModel, vectorize  # noqa: E402
from neyra.model import GPT  # noqa: E402
from neyra.skills import Memory, calculate, now_line  # noqa: E402
from neyra.tokenizer import BPETokenizer  # noqa: E402

PASS, FAIL = 0, 0


def check(name: str, fn) -> None:
    global PASS, FAIL
    try:
        fn()
        PASS += 1
        print(f"  ✓ {name}")
    except AssertionError as e:
        FAIL += 1
        print(f"  ✗ {name}: {e}")
    except Exception as e:  # noqa: BLE001
        FAIL += 1
        print(f"  ✗ {name}: {type(e).__name__}: {e}")


def test_tokenizer_roundtrip() -> None:
    tok = BPETokenizer.load(os.path.join(ROOT, "weights/tokenizer.json"))
    for s in ["Привет, мир!", "Все счастливые семьи похожи друг на друга.",
              "Числа: 3.14 и 42.", "Ёлка, ёжик, щука — ъ ь э ю я."]:
        assert tok.decode(tok.encode(s)) == s, f"roundtrip сломался: {s!r}"
    ids = tok.encode("Нейра учится говорить по-русски.")
    assert len(ids) < len("Нейра учится говорить по-русски."), "BPE не сжимает текст"


def test_gradients() -> None:
    np.random.seed(0)
    m = GPT(vocab_size=11, d_model=8, n_layers=1, n_heads=2, ctx=6, seed=2)
    m.params = {k: v.astype(np.float64) for k, v in m.params.items()}
    rng = np.random.default_rng(1)
    idx = rng.integers(0, 11, (2, 6)).astype(np.int32)
    tgt = rng.integers(0, 11, (2, 6)).astype(np.int32)
    _, _, cache = m.forward(idx, tgt)
    g = m.backward(cache)
    p = m.params["l0_w1"]
    j = (3, 5)
    eps = 1e-6
    old = p[j]
    p[j] = old + eps
    lp, _, _ = m.forward(idx, tgt)
    p[j] = old - eps
    lm, _, _ = m.forward(idx, tgt)
    p[j] = old
    num = (lp - lm) / (2 * eps)
    ana = g["l0_w1"][j]
    assert abs(num - ana) < 1e-4 * max(1.0, abs(num)), f"grad {num} != {ana}"


def test_calculator() -> None:
    cases = {
        "сколько будет 2+2": "4",
        "15 умножить на 7": "105",
        "144 / 12": "12",
        "корень из 144": "12",
        "2 в 10 степени": "1024",
        "100 минус 13": "87",
        "5 в квадрате": "25",
    }
    for q, expect in cases.items():
        got = calculate(q)
        assert got is not None, f"не посчитал: {q}"
        assert got.split("—")[0].strip() == expect, f"{q} → {got}, ждали {expect}"
    assert calculate("привет, как дела") is None, "посчитал не-пример"
    assert calculate("1/0") is None, "деление на ноль должно отсекаться"


def test_time() -> None:
    line = now_line()
    assert "Сейчас" in line and "UTC" in line, line


def test_memory(tmp: str = "data/_test_memory.json") -> None:
    path = os.path.join(ROOT, tmp)
    if os.path.exists(path):
        os.remove(path)
    m = Memory(path)
    m.store("меня зовут Тест")
    m.store("я люблю горы")
    m2 = Memory(path)
    assert m2.name == "Тест", m2.name
    assert any("горы" in f["text"] for f in m2.facts)
    os.remove(path)


def test_intent() -> None:
    p = os.path.join(ROOT, "weights/intent.npz")
    if not os.path.exists(p):
        raise AssertionError("нет weights/intent.npz — обучите scripts/train_intent.py")
    m = IntentModel.load(p)
    probes = [("привет", "greeting"), ("сколько будет 3*3", "math"),
              ("расскажи анекдот", "joke"), ("запомни, что я люблю чай", "memory_store")]
    for text, want in probes:
        got, conf, _ = m.predict(text)
        assert got == want, f"{text!r} → {got} ({conf:.2f}), ждали {want}"
    assert vectorize("привет").shape == (2048,)


def test_homework() -> None:
    # линейное уравнение решается с проверкой
    lin = solve_equation("2x + 5", "15")
    assert lin and "x = 5" in lin, lin
    # квадратное — через дискриминант
    sq = solve_equation("x**2 - 5x + 6", "0")
    assert sq and "x₁" in sq and "3" in sq and "2" in sq, sq
    # без корней — честно
    no = solve_equation("x**2 + 4", "0")
    assert no and "нет" in no.lower(), no
    # каркас сочинения
    essay = solve_homework("напиши сочинение на тему образ Татьяны Лариной")
    assert essay and "План по шагам" in essay and "тезис" in essay, essay
    # проверка присланного текста
    rev = check_essay("проверь моё сочинение: " + "Я считаю, что лес важен. " * 20)
    assert rev and "Проверила" in rev and "/8" in rev, rev
    # не домашка — не отвечаем
    assert solve_homework("расскажи про котов") is None
    assert not looks_like_homework("как дела")


def test_end_to_end() -> None:
    from neyra.brain import Neyra
    n = Neyra(load_lm=False)
    r = n.handle("сколько будет 6*7")
    assert "42" in r["reply"], r["reply"]
    r = n.handle("что такое трансформер")
    assert r["source"] == "знания" and "внимани" in r["reply"].lower(), r["reply"]
    r = n.handle("который час")
    assert "Сейчас" in r["reply"], r["reply"]
    r = n.handle("сделай дз: реши уравнение 2x + 5 = 15")
    assert r["intent"] == "homework" and "x = 5" in r["reply"], r["reply"]


if __name__ == "__main__":
    print("Тесты Нейры")
    check("токенизатор: encode/decode без потерь", test_tokenizer_roundtrip)
    check("модель: backprop совпадает с конечными разницами", test_gradients)
    check("калькулятор: примеры и защита", test_calculator)
    check("время и дата", test_time)
    check("память: сохранение и чтение", test_memory)
    check("классификатор намерений", test_intent)
    check("домашка: уравнения и каркас сочинения", test_homework)
    check("сквозной ответ через мозг", test_end_to_end)
    print(f"\nИтого: {PASS} успешно, {FAIL} с ошибками")
    sys.exit(0 if FAIL == 0 else 1)
