"""Свой классификатор намерений: хешированные символьные n-граммы + MLP на NumPy.

Это «понимающая» часть Нейры: она решает, что от неё хотят — поздоровались,
спросили факт, попросили посчитать, сочинить текст или запомнить что-то.
Обучение — здесь же, в train(), без внешних библиотек.
"""
from __future__ import annotations

import json
import zlib

import numpy as np

DIM = 2048
HIDDEN = 160

INTENTS = [
    "greeting", "farewell", "thanks", "who_are_you", "how_are_you",
    "capabilities", "about_training", "math", "timedate", "generate",
    "knowledge", "memory_store", "memory_recall", "praise", "insult",
    "joke", "help_me", "yes", "no",
]


def buckets(text: str) -> dict[int, float]:
    """Символьные 3/4-граммы + слова + биграммы слов, разложенные по корзинам."""
    out: dict[int, float] = {}
    t = " ".join(text.lower().split())
    words = [w for w in __import__("re").findall(r"[а-яёa-z0-9]+", t)]
    for w in words:
        k = zlib.crc32(("w:" + w).encode())
        out[k % DIM] = out.get(k % DIM, 0.0) + 1.0
        padded = f"<{w}>"
        for n in (3, 4):
            for i in range(len(padded) - n + 1):
                g = padded[i:i + n]
                k = zlib.crc32((f"{n}:{g}").encode())
                out[k % DIM] = out.get(k % DIM, 0.0) + 0.6
    for a, b in zip(words, words[1:]):
        k = zlib.crc32((f"b:{a}_{b}").encode())
        out[k % DIM] = out.get(k % DIM, 0.0) + 0.8
    return out


def vectorize(text: str) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    for i, val in buckets(text).items():
        v[i] += val
    n = float(np.linalg.norm(v))
    if n > 0:
        v /= n
    return v


def vectorize_many(texts) -> np.ndarray:
    m = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        m[i] = vectorize(t)
    return m


class IntentModel:
    def __init__(self, classes: list[str] | None = None, seed: int = 0):
        self.classes = classes or INTENTS
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": (rng.standard_normal((DIM, HIDDEN)) * np.sqrt(2 / DIM)).astype(np.float32),
            "b1": np.zeros(HIDDEN, np.float32),
            "W2": (rng.standard_normal((HIDDEN, len(self.classes))) * np.sqrt(1 / HIDDEN)).astype(np.float32),
            "b2": np.zeros(len(self.classes), np.float32),
        }

    def logits(self, X: np.ndarray) -> np.ndarray:
        h = np.maximum(0, X @ self.params["W1"] + self.params["b1"])
        self._h = h
        self._x = X
        return h @ self.params["W2"] + self.params["b2"]

    def predict(self, text: str) -> tuple[str, float, dict[str, float]]:
        X = vectorize(text)[None, :]
        z = self.logits(X)[0].astype(np.float64)
        z -= z.max()
        p = np.exp(z)
        p /= p.sum()
        i = int(p.argmax())
        dist = {c: round(float(p[j]), 4) for j, c in enumerate(self.classes)}
        return self.classes[i], float(p[i]), dist

    # ------------------------------------------------------------------ обучение
    @staticmethod
    def _augment(text: str, rng: np.random.Generator) -> str:
        """Простая аугментация: выкинуть слово, переставить слова, добавить опечатку.
        Без неё MLP на 300 примерах просто запоминает фразы."""
        words = text.split()
        if len(words) < 3:
            return text
        r = rng.random()
        if r < 0.35:
            del words[int(rng.integers(len(words)))]
        elif r < 0.6:
            i, j = rng.integers(len(words), size=2)
            words[i], words[j] = words[j], words[i]
        elif r < 0.75:
            i = int(rng.integers(len(words)))
            w = words[i]
            if len(w) > 3:
                j = int(rng.integers(1, len(w) - 1))
                words[i] = w[:j] + w[j + 1:]
        return " ".join(words)

    def train(self, data: dict[str, list[str]], epochs: int = 400, lr: float = 3e-3,
              verbose: bool = True, weight_decay: float = 2e-3,
              dropout: float = 0.15, patience: int = 60) -> float:
        texts, labels = [], []
        for cls, samples in data.items():
            for s in samples:
                texts.append(s)
                labels.append(self.classes.index(cls))
        rng = np.random.default_rng(0)

        # внутренний сплит: по нему выбираем лучшую эпоху, а не по обучающей
        order = rng.permutation(len(texts))
        n_val = max(len(self.classes), int(0.18 * len(texts)))
        val_idx, tr_idx = order[:n_val], order[n_val:]
        Xtr = vectorize_many([texts[i] for i in tr_idx])
        Ytr = np.zeros((len(tr_idx), len(self.classes)), np.float32)
        Ytr[np.arange(len(tr_idx)), np.array([labels[i] for i in tr_idx])] = 1.0
        Xva = vectorize_many([texts[i] for i in val_idx])
        yva = np.array([labels[i] for i in val_idx])
        tr_texts = [texts[i] for i in tr_idx]
        tr_labels = [labels[i] for i in tr_idx]

        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        best = (1e9, -1, {k: p.copy() for k, p in self.params.items()})
        step = 0
        for ep in range(1, epochs + 1):
            # каждый шаг — свежая аугментация всего train-набора
            aug = [self._augment(t, rng) if rng.random() < 0.6 else t for t in tr_texts]
            X = vectorize_many(aug)
            Y = np.zeros((len(aug), len(self.classes)), np.float32)
            Y[np.arange(len(aug)), np.array(tr_labels)] = 1.0

            z = self.logits(X).astype(np.float64)
            z -= z.max(-1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(-1, keepdims=True)
            loss = float(-(Y * np.log(p + 1e-9)).sum(-1).mean())

            h = self._h
            mask = (rng.random(h.shape) > dropout).astype(np.float32) / (1 - dropout)
            hd = h * mask
            dz = ((p - Y) / len(X)).astype(np.float32)
            dh = (dz @ self.params["W2"].T) * mask * (h > 0)
            g = {
                "W2": hd.T @ dz, "b2": dz.sum(0),
                "W1": self._x.T @ dh, "b1": dh.sum(0),
            }
            step += 1
            for k, prm in self.params.items():
                if prm.ndim == 2:
                    g[k] = g[k] + weight_decay * prm
                m[k] = 0.9 * m[k] + 0.1 * g[k]
                v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
                mh = m[k] / (1 - 0.9 ** step)
                vh = v[k] / (1 - 0.999 ** step)
                prm -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)

            if ep % 5 == 0 or ep == 1:
                zv = self.logits(Xva).astype(np.float64)
                zv -= zv.max(-1, keepdims=True)
                pv = np.exp(zv)
                pv /= pv.sum(-1, keepdims=True)
                vloss = float(-np.log(pv[np.arange(len(yva)), yva] + 1e-9).mean())
                vacc = float((pv.argmax(-1) == yva).mean())
                if vloss < best[0] - 1e-4:
                    best = (vloss, ep, {k: pr.copy() for k, pr in self.params.items()})
                elif ep - best[1] > patience:
                    if verbose:
                        print(f"  ранняя остановка на эпохе {ep} (лучшая {best[1]})")
                    break
                if verbose and ep % 50 == 0:
                    print(f"  эпоха {ep:4d} | loss {loss:.4f} | val {vloss:.4f} | "
                          f"val-точность {vacc * 100:.1f}%")

        self.params = best[2]
        X = vectorize_many(texts)
        Y = np.zeros((len(texts), len(self.classes)), np.float32)
        Y[np.arange(len(texts)), np.array(labels)] = 1.0
        acc = float((self.logits(X).argmax(-1) == Y.argmax(-1)).mean())
        if verbose:
            print(f"  лучшая эпоха: {best[1]} (val loss {best[0]:.4f}); "
                  f"точность на всей разметке {acc * 100:.1f}%")
        return acc

    # -------------------------------------------------------------- сериализация
    def save(self, path: str) -> None:
        np.savez_compressed(path, **self.params,
                            classes=np.array(self.classes, dtype=object))
        with open(path + ".json", "w", encoding="utf-8") as f:
            json.dump({"dim": DIM, "hidden": HIDDEN, "classes": self.classes}, f,
                      ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "IntentModel":
        with np.load(path, allow_pickle=True) as z:
            classes = [str(c) for c in z["classes"]]
            m = cls(classes)
            for k in m.params:
                m.params[k] = z[k].astype(np.float32)
        return m
