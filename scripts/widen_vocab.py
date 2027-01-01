#!/usr/bin/env python3
"""Расширение словаря без обучения с нуля.

Проблема: если обучить токенизатор с большим словарём, id токенов смещаются и
старые веса не подходят — приходится учить модель заново.

Решение: переносить веса по *тексту* токена, а не по номеру.
  1. для каждого старого токена берём его строку и кодируем новым словарём;
     если получился ровно один токен — копируем его вектор;
  2. остальные новые токены — это мерджи двух уже известных; их вектор
     инициализируем средним по «родителям» (в порядке мерджей, снизу вверх);
  3. всё остальное (блоки, нормы) переносится как есть.

Так словарь 3000 → 6000 стоит не 8000 шагов с нуля, а короткого дообучения.

    python3 scripts/widen_vocab.py --old weights/lm_3000.npz \\
        --old-tokenizer weights/tokenizer_3000.json \\
        --new-tokenizer weights/tokenizer.json --out weights/lm_wide.npz
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from neyra.console import setup_console  # noqa: E402

setup_console()
from neyra.tokenizer import BPETokenizer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="weights/lm_3000.npz")
    ap.add_argument("--old-tokenizer", default="weights/tokenizer_3000.json")
    ap.add_argument("--new-tokenizer", default="weights/tokenizer.json")
    ap.add_argument("--out", default="weights/lm_wide.npz")
    a = ap.parse_args()

    old = BPETokenizer.load(a.old_tokenizer)
    new = BPETokenizer.load(a.new_tokenizer)
    if new.vocab_size <= old.vocab_size:
        print("новый словарь не больше старого — нечего расширять")
        return 1
    if new.vocab_size < old.vocab_size:
        print("уменьшать словарь так нельзя")
        return 1

    w = dict(np.load(a.old))
    old_wte = w["wte"]
    d = old_wte.shape[1]
    wte = np.zeros((new.vocab_size, d), dtype=np.float32)

    # 1) инициализация по мерджам: вектор = среднее по родителям
    filled = np.zeros(new.vocab_size, dtype=bool)
    wte[:256] = old_wte[:256]
    filled[:256] = True
    for m, (a_id, b_id) in enumerate(new.merges):
        tid = 256 + m
        if tid >= new.vocab_size:
            break
        if filled[tid]:
            continue
        if a_id < new.vocab_size and b_id < new.vocab_size and filled[a_id] and filled[b_id]:
            wte[tid] = (wte[a_id] + wte[b_id]) * 0.5
            filled[tid] = True

    # 2) перенос по тексту токена (точное совпадение важнее среднего)
    moved = 0
    for i in range(old.vocab_size):
        text = old.token_text(i)
        if not text:
            continue
        ids = new.encode(text)
        if len(ids) == 1:
            wte[ids[0]] = old_wte[i]
            filled[ids[0]] = True
            moved += 1

    # 3) что осталось пустым — маленький шум, чтобы не было нулей
    rng = np.random.default_rng(0)
    empty = ~filled
    if empty.any():
        wte[empty] = rng.normal(0, 0.02, size=(int(empty.sum()), d)).astype(np.float32)

    w["wte"] = wte
    np.savez(a.out, **w)
    # метаданные формы модели берём у старой — иначе GPT.load не соберётся
    try:
        with open(a.old + ".json", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        meta = {}
    meta.update({"steps": 0, "best_val": None, "dtype": "float32",
                 "vocab_size": new.vocab_size,
                 "history": f"перенос с {old.vocab_size} на {new.vocab_size} токенов, "
                            f"перенесено по тексту {moved}"})
    with open(a.out + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"✓ {a.out}: {old.vocab_size} → {new.vocab_size} токенов, "
          f"перенесено по тексту {moved} ({100 * moved / old.vocab_size:.1f}%), "
          f"по мерджам {int(filled.sum()) - moved}, случайных {int(empty.sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
