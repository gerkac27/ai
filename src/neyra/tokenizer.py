"""Байтовый BPE-токенизатор, написанный с нуля (без tokenizers/sentencepiece).

Идея: текст режется на куски (слова/числа/пунктуация/пробелы), внутри каждого
куска байты UTF-8 склеиваются в частые пары. Никаких «неизвестных» токенов нет,
потому что базовый алфавит — все 256 байтов.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from functools import lru_cache

# кусок = необязательный пробел + (слово | число | пунктуация) | просто пробелы
SPLIT = re.compile(r"\s?[^\W\d_]+|\s?\d+|\s?[^\w\s]+|\s+", re.UNICODE)


class BPETokenizer:
    def __init__(self) -> None:
        self.merges: list[tuple[int, int]] = []
        self.ranks: dict[tuple[int, int], int] = {}
        self.vocab_size = 256

    # ---------------------------------------------------------------- обучение
    def train(self, text: str, vocab_size: int = 3000, verbose: bool = True) -> None:
        chunks = Counter(SPLIT.findall(text))
        # редкие куски не влияют на словарь, но жрут время — оставляем частые
        chunk_items = [(tuple(c.encode("utf-8")), n) for c, n in chunks.items()]
        if verbose:
            print(f"  уникальных кусков: {len(chunk_items)}")

        ids = list(range(len(chunk_items)))
        toks: dict[int, list[int]] = {i: list(chunk_items[i][0]) for i in ids}
        cnt: dict[int, int] = {i: chunk_items[i][1] for i in ids}

        pairs: Counter[tuple[int, int]] = Counter()
        where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for i in ids:
            t = toks[i]
            for a, b in zip(t, t[1:]):
                pairs[(a, b)] += cnt[i]
                where[(a, b)].add(i)

        merges: list[tuple[int, int]] = []
        next_id = 256
        while next_id < vocab_size and pairs:
            (a, b), freq = max(pairs.items(), key=lambda kv: kv[1])
            if freq < 2:
                break
            merges.append((a, b))
            affected = list(where.pop((a, b), ()))
            new_id = next_id
            next_id += 1
            for i in affected:
                t = toks[i]
                # снимаем старые счётчики пар этого куска
                for x, y in zip(t, t[1:]):
                    pairs[(x, y)] -= cnt[i]
                    if pairs[(x, y)] <= 0:
                        pairs.pop((x, y), None)
                # склеиваем
                out, j = [], 0
                while j < len(t):
                    if j + 1 < len(t) and t[j] == a and t[j + 1] == b:
                        out.append(new_id)
                        j += 2
                    else:
                        out.append(t[j])
                        j += 1
                toks[i] = out
                # ставим новые счётчики
                for x, y in zip(out, out[1:]):
                    pairs[(x, y)] += cnt[i]
                    where[(x, y)].add(i)
            # периодически пересобираем индекс пар, чтобы не копить мусор
            if len(merges) % 300 == 0:
                pairs.clear()
                where.clear()
                for i in ids:
                    t = toks[i]
                    for p in zip(t, t[1:]):
                        pairs[p] += cnt[i]
                        where[p].add(i)
            if verbose and len(merges) % 250 == 0:
                print(f"  мерджей: {len(merges)}  лучшее: {freq}  пар в работе: {len(pairs)}")

        self.merges = merges
        self.ranks = {p: i for i, p in enumerate(merges)}
        self.vocab_size = 256 + len(merges)

    # ---------------------------------------------------------------- кодирование
    @lru_cache(maxsize=1 << 18)
    def _encode_chunk(self, chunk: str) -> tuple[int, ...]:
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            best, best_rank = None, None
            for p in zip(ids, ids[1:]):
                r = self.ranks.get(p)
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = p, r
            if best is None:
                break
            a, b = best
            new_id = 256 + best_rank
            out, j = [], 0
            while j < len(ids):
                if j + 1 < len(ids) and ids[j] == a and ids[j + 1] == b:
                    out.append(new_id)
                    j += 2
                else:
                    out.append(ids[j])
                    j += 1
            ids = out
        return tuple(ids)

    def encode(self, text: str, add_bos: bool = False) -> list[int]:
        out: list[int] = []
        for chunk in SPLIT.findall(text):
            out.extend(self._encode_chunk(chunk))
        if add_bos:
            out = [self.bos_id] + out
        return out

    @lru_cache(maxsize=1 << 18)
    def _token_bytes(self, tid: int) -> bytes:
        # id -> байты: 0..255 это сами байты, дальше разворачиваем мерджи
        if tid < 256:
            return bytes((tid,))
        a, b = self.merges[tid - 256]
        return self._token_bytes(a) + self._token_bytes(b)

    def decode(self, ids) -> str:
        b = b"".join(self._token_bytes(int(i)) for i in ids)
        return b.decode("utf-8", "replace")

    def token_text(self, tid: int) -> str:
        return self._token_bytes(int(tid)).decode("utf-8", "replace")

    def token_bytes(self, tid: int) -> bytes:
        """Сырые байты токена — нужно, чтобы аккуратно склеивать поток генерации."""
        return self._token_bytes(int(tid))

    # ---------------------------------------------------------------- сериализация
    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {"version": 1, "merges": [[a, b] for a, b in self.merges]},
                f,
            )

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        t = cls()
        t.merges = [(a, b) for a, b in data["merges"]]
        t.ranks = {p: i for i, p in enumerate(t.merges)}
        t.vocab_size = 256 + len(t.merges)
        return t


class CharTokenizer:
    """Простой резервный токенизатор (побуквенный) — если BPE не обучен."""

    def __init__(self, text: str | None = None) -> None:
        chars = sorted(set(text or "")) or list("абвгдежзийклмнопрстуфхцчшщъыьэюя ")
        self.itos = chars
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.vocab_size = len(chars)
        self.merges = []

    def encode(self, text: str, add_bos: bool = False) -> list[int]:
        return [self.stoi.get(c, 0) for c in text]

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    def token_text(self, tid: int) -> str:
        return self.itos[int(tid)]
