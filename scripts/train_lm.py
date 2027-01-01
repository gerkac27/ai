#!/usr/bin/env python3
"""Обучение Нейра-ЛМ (свой трансформер, NumPy) на русском корпусе.

    python3 scripts/train_lm.py --minutes 30
    python3 scripts/train_lm.py --resume --minutes 30     # продолжить обучение

Пишет weights/lm.npz (+ .json с конфигом) и logs/train.jsonl с историей лосса.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from neyra.console import ensure_data, setup_console  # noqa: E402
from neyra.model import AdamW, GPT  # noqa: E402
from neyra.tokenizer import BPETokenizer  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
setup_console()


def tokens_for(corpus_path: str, tok_path: str, cache_path: str) -> np.ndarray:
    for path, what in ((corpus_path, "корпус"), (tok_path, "словарь токенизатора")):
        if not os.path.exists(path):
            raise SystemExit(
                f"\nНе найден {what}: {path}\n"
                f"Соберите данные: python3 scripts/fetch_corpus.py "
                f"и python3 scripts/train_tokenizer.py\n"
                f"Или запустите обучение ещё раз — скрипт достроит всё сам.")
    stamp = f"{os.path.getmtime(corpus_path)}:{os.path.getmtime(tok_path)}"
    if os.path.exists(cache_path) and os.path.exists(cache_path + ".stamp"):
        if open(cache_path + ".stamp").read().strip() == stamp:
            return np.load(cache_path)
    tok = BPETokenizer.load(tok_path)
    text = open(corpus_path, encoding="utf-8").read()
    t0 = time.time()
    ids = np.array(tok.encode(text), dtype=np.uint16)
    np.save(cache_path, ids)
    open(cache_path + ".stamp", "w").write(stamp)
    print(f"токенизация: {len(ids):,} токенов за {time.time() - t0:.1f} c")
    return ids


def batches(data: np.ndarray, batch: int, ctx: int, rng: np.random.Generator):
    ix = rng.integers(0, len(data) - ctx - 1, size=batch)
    x = np.stack([data[i:i + ctx] for i in ix]).astype(np.int32)
    y = np.stack([data[i + 1:i + 1 + ctx] for i in ix]).astype(np.int32)
    return x, y


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=os.path.join(ROOT, "data/corpus.txt"))
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "weights/tokenizer.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "weights/lm.npz"))
    ap.add_argument("--log", default=os.path.join(ROOT, "logs/train.jsonl"))
    ap.add_argument("--d-model", type=int, default=160)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--min-lr-frac", type=float, default=0.06)
    ap.add_argument("--warmup", type=int, default=120)
    ap.add_argument("--steps", type=int, default=0, help="0 = без ограничения по шагам")
    ap.add_argument("--minutes", type=float, default=0, help="мягкий лимит времени")
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)

    # свежий клон: нет корпуса/словаря/классификатора — достраиваем сами
    ensure_data(ROOT, corpus=a.corpus, tokenizer=a.tokenizer)

    tok = BPETokenizer.load(a.tokenizer)
    data = tokens_for(a.corpus, a.tokenizer, os.path.join(ROOT, "data/tokens.npy"))
    val = data[-400_000:]
    train = data[:-400_000]
    print(f"токенов: train {len(train):,} / val {len(val):,}")

    ckpt = a.out
    started = 0.0
    best_val = float("inf")
    if a.resume and os.path.exists(ckpt) and os.path.exists(ckpt + ".json"):
        model = GPT.load(ckpt)
        meta = getattr(model, "meta", {})
        started = float(meta.get("steps", 0))
        bv = meta.get("best_val")
        best_val = float(bv) if bv not in (None, "") else float("inf")
        print(f"продолжаю с шага {int(started)}, лучший val {best_val:.4f}")
    else:
        model = GPT(tok.vocab_size, a.d_model, a.layers, a.heads, a.ctx, seed=a.seed)
    print(f"модель: {model.num_params():,} параметров "
          f"(d_model={model.d_model}, слоёв={model.n_layers}, голов={model.n_heads}, ctx={model.ctx})")

    opt = AdamW(model.params, lr=a.lr, weight_decay=0.02)
    rng = np.random.default_rng(a.seed + int(started))

    total_steps = a.steps or 10 ** 9
    t0 = time.time()
    log = open(a.log, "a", encoding="utf-8")
    step = int(started)
    ema = None
    tokens_done = 0
    tokens_per_step = a.batch * a.ctx

    def save(step: int, val_loss: float) -> None:
        model.save(ckpt, {"steps": step, "best_val": val_loss, "dtype": "float32",
                          "trained_on": "data/corpus.txt", "corpus_tokens": int(len(data))})

    try:
        while step < int(started) + total_steps:
            prog = step - int(started)
            # LR: разогрев + косинус до min_lr_frac
            if a.steps:
                horizon = a.steps
            elif a.minutes:
                horizon = max(300, int(a.minutes * 60 / 0.30))
            else:
                horizon = 4000
            if prog < a.warmup:
                lr = a.lr * (prog + 1) / a.warmup
            else:
                frac = min(1.0, (prog - a.warmup) / max(1, horizon - a.warmup))
                lr = a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * frac)))

            x, y = batches(train, a.batch, a.ctx, rng)
            loss, _, cache = model.forward(x, y)
            grads = model.backward(cache)
            gnorm = opt.step(model.params, grads, lr=lr, clip=1.0)
            step += 1
            tokens_done += tokens_per_step
            ema = loss if ema is None else 0.9 * ema + 0.1 * loss

            if step % 10 == 0:
                el = time.time() - t0
                rec = {"step": step, "loss": round(loss, 4), "ema": round(ema, 4),
                       "lr": round(lr, 6), "gnorm": round(gnorm, 3),
                       "tok_s": int(tokens_done / el), "elapsed": round(el, 1)}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(f"шаг {step:5d} | loss {ema:.4f} | lr {lr:.2e} | "
                      f"{rec['tok_s']:5d} ток/с | {el/60:.1f} мин", flush=True)

            if step % 200 == 0:
                vx, vy = batches(val, a.batch, a.ctx, np.random.default_rng(0))
                vloss, _, _ = model.forward(vx, vy)
                print(f"   валидация: {vloss:.4f}", flush=True)
                log.write(json.dumps({"step": step, "val": round(vloss, 4)}) + "\n")
                log.flush()
                if vloss < best_val:
                    best_val = vloss
                    model.save(ckpt + ".best.npz", {"steps": step, "best_val": vloss})

            if step % a.ckpt_every == 0:
                save(step, best_val)

            if a.minutes and (time.time() - t0) > a.minutes * 60:
                print("мягкий лимит времени — останавливаюсь")
                break
    except KeyboardInterrupt:
        print("\nостановлено пользователем")
    finally:
        save(step, best_val)
        log.close()
        print(f"✓ сохранено: {ckpt} (шаг {step}, val {best_val:.4f})")

    # демонстрационная генерация
    probe = "Утро было тихое, и"
    ids = tok.encode(probe)
    out = list(ids)
    gen = model.generate(np.array(ids, dtype=np.int32), max_new=60, temperature=0.8,
                         rng=np.random.default_rng(5))
    for t in gen:
        out.append(t)
    print("— образец:", tok.decode(out).replace("\n", " "))
    return 0


if __name__ == "__main__":
    sys.exit(main())
