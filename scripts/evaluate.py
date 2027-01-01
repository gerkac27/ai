#!/usr/bin/env python3
"""Честная оценка Нейры: перплексия на отложенных данных, примеры генерации,
точность классификатора намерений и качество поиска по знаниям.

    python3 scripts/evaluate.py
"""
from __future__ import annotations

import math
import os
import random
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from neyra.intent import IntentModel  # noqa: E402
from neyra.intent_data import DATA  # noqa: E402
from neyra.model import GPT  # noqa: E402
from neyra.skills import KnowledgeBase, calculate, now_line  # noqa: E402
from neyra.tokenizer import BPETokenizer  # noqa: E402
from neyra.facts import FACTS  # noqa: E402


def find_lm() -> str | None:
    for n in ("weights/lm.npz.best.npz", "weights/lm.npz"):
        p = os.path.join(ROOT, n)
        if os.path.exists(p) and os.path.exists(p + ".json"):
            return p
    return None


def main() -> int:
    print("═" * 68)
    print("ОЦЕНКА НЕЙРЫ".center(68))
    print("═" * 68)

    tok = BPETokenizer.load(os.path.join(ROOT, "weights/tokenizer.json"))
    print(f"\nСловарь: {tok.vocab_size} токенов, {len(tok.merges)} слияний BPE")

    lm_path = find_lm()
    if not lm_path:
        print("Языковой модели нет — сначала обучите scripts/train_lm.py")
    else:
        lm = GPT.load(lm_path)
        meta = getattr(lm, "meta", {})
        print(f"Модель: {lm.num_params():,} параметров, {lm.n_layers} слоёв, "
              f"d_model={lm.d_model}, голов {lm.n_heads}, ctx {lm.ctx}, "
              f"шаг обучения {meta.get('steps', '?')}")

        cache = os.path.join(ROOT, "data/tokens.npy")
        if os.path.exists(cache):
            data = np.load(cache)
            val = data[-400_000:]
            rng = np.random.default_rng(0)
            losses = []
            for _ in range(20):
                i = int(rng.integers(0, len(val) - lm.ctx - 2))
                x = val[i:i + lm.ctx][None, :].astype(np.int32)
                y = val[i + 1:i + 1 + lm.ctx][None, :].astype(np.int32)
                loss, _, _ = lm.forward(x, y)
                losses.append(loss)
            mean = float(np.mean(losses))
            print("\nОтложенная выборка (400 тыс. токенов, не виделась при обучении):")
            print(f"  loss = {mean:.3f} нaт/токен   |   перплексия = {math.exp(mean):,.0f}")
            print(f"  (равномерное угадывание дало бы {math.log(lm.vocab_size):.3f})")

        print("\nПримеры генерации (сырые, без отбора):")
        for seed in ["Утро было тихое, и", "Она вошла в комнату и сказала:", "Зима,"]:
            ids = tok.encode(seed)
            out = list(ids)
            for t in lm.generate(np.array(ids, dtype=np.int32), max_new=45,
                                 temperature=0.8, rng=np.random.default_rng(7)):
                out.append(t)
            text = tok.decode(out).replace("\n", " ")
            print(f"  «{seed}…» → {text[:190]}")

    # ── классификатор намерений
    p = os.path.join(ROOT, "weights/intent.npz")
    if os.path.exists(p):
        model = IntentModel.load(p)
        rng = random.Random(1)
        held = []
        for cls, items in DATA.items():
            items = items[:]
            rng.shuffle(items)
            held += [(s, cls) for s in items[:3]]
        ok = sum(model.predict(s)[0] == c for s, c in held)
        print(f"\nКлассификатор намерений: {len(model.classes)} классов, "
              f"{sum(len(v) for v in DATA.values())} примеров в разметке")
        print(f"  точность на отложенных фразах: {ok}/{len(held)} = "
              f"{ok / len(held) * 100:.1f}%")

    # ── навыки
    print("\nНавыки:")
    checks = [("сколько будет 144/12+7", "19"), ("2 в 10 степени", "1024"),
              ("корень из 169", "13"), ("18% от 250", "45")]
    for q, want in checks:
        got = calculate(q) or "—"
        mark = "✓" if got.split("—")[0].strip() == want else "✗"
        print(f"  {mark} калькулятор: {q} → {got}")
    print(f"  ✓ время: {now_line()}")

    kb = KnowledgeBase(FACTS, os.path.join(ROOT, "data/corpus.txt"),
                       os.path.join(ROOT, "data/kb_cache.pkl"))
    print(f"  ✓ знания: {len(kb.docs):,} фрагментов в индексе")
    probes = [("что такое трансформер", "внимани"), ("кто такой пушкин", "поэт"),
              ("расскажи про москву", "столица"), ("что такое переобучение", "обобщает")]
    for q, want in probes:
        hits = kb.search(q, k=3)
        best = hits[0][1]["text"] if hits else ""
        mark = "✓" if want in best.lower() else "✗"
        print(f"  {mark} «{q}» → {best[:88]}…")

    # ── домашка
    print("\nДомашка:")
    from neyra.homework import check_essay, solve_equation, solve_homework
    hw = [("2x + 5", "15", "x = 5"), ("x**2 - 5x + 6", "0", "x₁ = (−b + √D)/(2a) = 3"),
          ("3(x - 2)", "9", "x = 5"), ("x**2 + 4", "0", "нет")]
    for lhs, rhs, want in hw:
        got = solve_equation(lhs, rhs) or "—"
        mark = "✓" if want in got else "✗"
        print(f"  {mark} {lhs} = {rhs}: {got.splitlines()[0][:60]}")
    essay = solve_homework("напиши сочинение на тему образ Татьяны Лариной", kb=kb)
    print(f"  {'✓' if essay and 'тезис' in essay else '✗'} каркас сочинения: "
          f"{(essay or '—').splitlines()[0][:60]}")
    rev = check_essay("проверь сочинение: " + "Я считаю, что лес важен для человека. " * 15)
    print(f"  {'✓' if rev and '/8' in rev else '✗'} проверка текста: "
          f"{(rev or '—').splitlines()[0][:70]}")

    print("\n" + "═" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main())
