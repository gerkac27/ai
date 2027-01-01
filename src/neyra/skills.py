"""Навыки Нейры: математика, время, память и поиск по своим знаниям.

Всё написано здесь же, без сторонних библиотек: калькулятор на ast с белым
списком, TF-IDF/BM25-поиск по корпусу, память в обычном json.
"""
from __future__ import annotations

import ast
import json
import math
import os
import pickle
import re
import time
from collections import Counter
from datetime import datetime, timedelta, timezone

WORD = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)
SUFFIXES = ("иями", "ями", "ами", "ыми", "ими", "ого", "его", "ому", "ему",
            "ться", "тся", "ешь", "ете", "ишь", "ите", "лся", "лась", "лись",
            "ов", "ев", "ый", "ий", "ой", "ая", "ое", "ые", "их", "ых", "ую",
            "юю", "ем", "ом", "ах", "ях", "ам", "ям", "ии", "ия", "ей", "ью",
            "ть", "ет", "ют", "ут", "ит", "ат", "ят", "ла", "ли", "ло", "ный",
            "а", "я", "у", "ю", "ы", "и", "е", "о", "ь")
STOP = set("""и в во не что он на я с со как а то все она так его но да ты к у же вы за
было от для мы тебя их был по только ее мне было когда даже ну вот ли если уже или
ни быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей может они
тут где есть надо ней для мы что чтобы это этот эта эти то же ещё еще самый свой
своя свои очень при чем без более менее меня тебе нас вами ими тобой обо мне
такое такой такая такие такому кто кого кому чем чего это этот эта эти том
расскажи расскажите объясни объясните скажи скажите подскажи напомни
пожалуйста значит слово слова значение про нейра хочу знаешь знаете
можно давай мне мной тобою весь вся всё все также тоже очень самый самая
например вообще как-то что-то такой-то данный который которые""".split())


def stem(w: str) -> str:
    w = w.lower().replace("ё", "е")
    for s in SUFFIXES:
        if len(w) - len(s) >= 4 and w.endswith(s):
            return w[: -len(s)]
    return w


def same_root(a: str, b: str) -> bool:
    """Грубое совпадение корней: «любви»/«любовь», «Москве»/«москва».
    Усечённые стемы часто расходятся на беглой гласной — сравниваем основы."""
    if a == b:
        return True
    lcp = 0
    for x, y in zip(a, b):
        if x != y:
            break
        lcp += 1
    # общий префикс не короче 3 букв и почти вся основа
    return lcp >= 3 and lcp >= min(len(a), len(b)) - 1


def roots_overlap(a: set[str], b: set[str]) -> set[str]:
    return {x for x in a if any(same_root(x, y) for y in b)}


def root_hit(topic_terms: set[str], qterms: set[str]) -> bool:
    """Точное совпадение основ или «длинная» догадка.

    Грубое same_root спасает от беглых гласных («любви»/«любовь»), но на коротких
    основах врёт: «прив» (привет) и «причасти» (причастие) выглядят роднёй.
    Поэтому догадку разрешаем только для основ от 5 букв.
    """
    for t in topic_terms:
        for q in qterms:
            if t == q:
                return True
            # «кот» и «котов», «дождь» и «дождя»: одна основа — вложение
            if len(t) >= 3 and len(q) >= 3 and (t.startswith(q) or q.startswith(t)):
                return True
            if min(len(t), len(q)) >= 5 and same_root(t, q):
                return True
    return False


def normalize_query(text: str) -> str:
    """Для запроса выкидываем служебные слова: «что такое любовь» → «любовь»."""
    keep = [w for w in WORD.findall(text.lower().replace("ё", "е"))
            if len(w) >= 3 and w not in STOP]
    return " ".join(keep)


def terms(text: str) -> list[str]:
    out = []
    for w in WORD.findall(text.lower().replace("ё", "е")):
        if len(w) < 3 or w in STOP:
            continue
        out.append(stem(w))
    return out


# ─────────────────────────────────────────────────────────── калькулятор
ALLOWED = {
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Add, ast.Sub, ast.Mult,
    ast.Div, ast.Pow, ast.Mod, ast.USub, ast.UAdd, ast.FloorDiv, ast.Call, ast.Name,
    ast.Load, ast.Tuple,
}
SAFE_FUNCS = {
    "sqrt": math.sqrt, "abs": abs, "round": round, "sin": math.sin, "cos": math.cos,
    "tan": math.tan, "log": math.log, "ln": math.log, "exp": math.exp,
    "floor": math.floor, "ceil": math.ceil, "fact": math.factorial,
}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("не число")
    if isinstance(node, ast.BinOp):
        a, b = _eval_node(node.left), _eval_node(node.right)
        op = node.op
        if isinstance(op, ast.Div) and b == 0:
            raise ZeroDivisionError
        if isinstance(op, ast.Pow) and (abs(b) > 64 or abs(a) > 1e6):
            raise ValueError("слишком большая степень")
        if isinstance(op, ast.Mult):
            return a * b
        if isinstance(op, ast.Add):
            return a + b
        if isinstance(op, ast.Sub):
            return a - b
        if isinstance(op, ast.Div):
            return a / b
        if isinstance(op, ast.Pow):
            return a ** b
        if isinstance(op, ast.Mod):
            return a % b
        if isinstance(op, ast.FloorDiv):
            return a // b
        raise ValueError("операция")
    if isinstance(node, ast.UnaryOp):
        v = _eval_node(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id not in SAFE_FUNCS:
            raise ValueError("функция")
        return SAFE_FUNCS[node.func.id](*[_eval_node(a) for a in node.args])
    raise ValueError("узел")


def normalize_math(text: str) -> str:
    t = " " + text.lower().replace(",", ".") + " "
    repl = [
        (r"\bумножить на\b", "*"), (r"\bумнож на\b", "*"), (r"\bраз умножить\b", "*"),
        (r"\bплюс\b", "+"), (r"\bминус\b", "-"), (r"\bприбавить\b", "+"),
        (r"\bотнять\b", "-"), (r"\bвычесть\b", "-"),
        (r"\bразделить на\b", "/"), (r"\bподелить на\b", "/"), (r"\bделить на\b", "/"),
        (r"\bв квадрате\b", "**2"), (r"\bв кубе\b", "**3"),
        (r"\bв\s+(\d+)\s*(?:й|ой)?\s*степени\b", r"**\1"),
        (r"(\d+(?:\.\d+)?)\s*%\s*от\s*", r"\1/100*"),
        (r"\bв степени\b", "**"), (r"\bкорень из\b", "sqrt"),
        (r"\bквадратный корень из\b", "sqrt"), (r"\bпроцент(?:ов|а)? от\b", "/100*"),
        (r"\bсколько будет\b", ""), (r"\bпосчитай\b", ""), (r"\bвычисли\b", ""),
        (r"\bреши\b", ""), (r"\bчему равно\b", ""), (r"\bчему равен\b", ""),
        (r"\bсколько это\b", ""), (r"\bнайди\b", ""), (r"\bравно\b", ""),
        (r"\bпожалуйста\b", ""), (r"\bнейра\b", ""), (r"[?=]", ""),
    ]
    for pat, rep in repl:
        t = re.sub(pat, rep, t)
    t = t.replace("^", "**").replace("х", "*").replace("x", "*").replace("×", "*")
    t = t.replace(":", "/").replace("÷", "/")
    return t


def looks_like_math(text: str) -> bool:
    t = normalize_math(text)
    if sum(ch.isdigit() for ch in t) < 1:
        return False
    if re.search(r"\d\s*[\+\-\*/]", t):
        return True
    if re.search(r"\b(sqrt|abs|sin|cos|tan|log|ln|exp|fact|floor|ceil|round)\b", t):
        return True
    return False


def calculate(text: str) -> str | None:
    if not looks_like_math(text):
        return None
    t = normalize_math(text)
    # вытаскиваем самый длинный кусок, похожий на выражение
    cands = re.findall(r"[0-9.()+\-*/% ]+|[0-9.()+\-*/% ]*(?:sqrt|abs|round|sin|cos|tan|log|exp|fact)[0-9.()+\-*/%, ]*", t)
    cands = sorted((c.strip(" .+-*/") for c in cands), key=len, reverse=True)
    for c in cands:
        c = c.replace(" ", "")
        if not c or not any(ch.isdigit() for ch in c):
            continue
        # «корень из 144» → sqrt144 → sqrt(144)
        c = re.sub(r"\b(sqrt|abs|sin|cos|tan|log|ln|exp|fact|floor|ceil|round)"
                   r"(\d+(?:\.\d+)?)", r"\1(\2)", c)
        try:
            tree = ast.parse(c, mode="eval")
        except SyntaxError:
            continue
        if not all(type(n) in ALLOWED for n in ast.walk(tree)):
            continue
        try:
            val = _eval_node(tree)
        except Exception:
            continue
        return f"{_fmt(val)}  —  {c} = {_fmt(val)}"
    return None


def fmt_num(v: float) -> str:
    return _fmt(v)


def _fmt(v) -> str:
    if isinstance(v, complex):
        return "не число"
    if isinstance(v, float):
        if abs(v) >= 1e15:
            return f"{v:.4e}"
        if abs(v - round(v)) < 1e-12:
            return str(int(round(v)))
        return f"{v:.10g}"
    if isinstance(v, int) and abs(v) > 10 ** 15:
        return f"{v:.4e}"
    return str(v)


# ─────────────────────────────────────────────────────────── время
def now_line() -> str:
    tz = timezone(timedelta(hours=5))          # Оренбург, UTC+5
    n = datetime.now(tz)
    months = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля",
              "августа", "сентября", "октября", "ноября", "декабря"]
    days = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота",
            "воскресенье"]
    n_utc = datetime.now(timezone.utc)
    return (f"Сейчас {n:%H:%M} по Оренбургу ({n_utc:%H:%M} UTC), "
            f"{days[n.weekday()]}, {n.day} {months[n.month - 1]} {n.year} года.")


# ─────────────────────────────────────────────────────────── память
class Memory:
    def __init__(self, path: str):
        self.path = path
        self.facts: list[dict] = []
        self.name: str | None = None
        if os.path.exists(path):
            try:
                data = json.load(open(path, encoding="utf-8"))
                self.facts = data.get("facts", [])
                self.name = data.get("name")
            except Exception:
                pass

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        json.dump({"facts": self.facts, "name": self.name},
                  open(self.path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    def store(self, text: str) -> str:
        text = text.strip(" .,!?")
        m = re.search(r"меня зовут\s+([А-ЯЁA-Z][а-яёa-z\-]+|[а-яёa-z\-]+)", text, re.I)
        named = False
        if m:
            self.name = m.group(1).capitalize()
            named = True
        elif (mm := re.search(r"\bя\s+([А-ЯЁ][а-яё\-]+)\b", text)) and not self.name:
            self.name = mm.group(1)
            named = True
        # «меня зовут X» храним как имя, а не как отдельный факт
        if named and len(text) < 40 and not any(
                k in text.lower() for k in ("люблю", "живу", "учусь", "работаю", "не люблю")):
            self.save()
            return text
        if not any(f["text"].lower() == text.lower() for f in self.facts):
            self.facts.append({"text": text, "at": time.time()})
            self.facts = self.facts[-40:]
        self.save()
        return text

    def recall(self) -> str:
        if not self.facts and not self.name:
            return ("Пока в памяти пусто. Скажи «запомни, что…» — и я сохраню это "
                    "в файл data/memory.json, а потом смогу вспомнить.")
        parts = []
        if self.name:
            parts.append(f"Тебя зовут {self.name}.")
        if self.facts:
            parts.append("Вот что я запомнила:")
            for f in self.facts[-8:]:
                parts.append("• " + f["text"])
        return "\n".join(parts)


# ─────────────────────────────────────────────────────────── знания
class KnowledgeBase:
    """TF-IDF поиск по фактам + фрагментам корпуса, который читала модель."""

    CACHE_VERSION = 4      # менять при изменении структуры индекса

    def __init__(self, facts: dict[str, str], corpus_path: str | None = None,
                 cache_path: str | None = None, max_sentences: int = 60_000):
        self.facts = facts
        self.docs: list[dict] = []          # {"text", "terms", "source"}
        self.df: Counter = Counter()
        self.idf: dict[str, float] = {}
        self.vecs: list[dict[str, float]] = []
        if cache_path and os.path.exists(cache_path):
            try:
                data = pickle.load(open(cache_path, "rb"))
                if (data.get("version") == self.CACHE_VERSION
                        and data.get("facts_sig") == self._facts_sig()
                        and all("topic_terms" in d for d in data["docs"]
                                if d["source"] == "fact")):
                    self.docs, self.idf, self.vecs = (data["docs"], data["idf"],
                                                      data["vecs"])
                    return
            except Exception:
                pass
        self._add_facts()
        if corpus_path and os.path.exists(corpus_path):
            self._add_corpus(corpus_path, max_sentences)
        self._build()
        if cache_path:
            try:
                pickle.dump({"version": self.CACHE_VERSION, "docs": self.docs,
                             "facts_sig": self._facts_sig(),
                             "idf": self.idf, "vecs": self.vecs},
                            open(cache_path, "wb"))
            except Exception:
                pass

    def _facts_sig(self) -> int:
        """Подпись набора фактов: поменял facts.py — кэш пересобирается сам."""
        import zlib
        return zlib.crc32("|".join(f"{k}={v}" for k, v in sorted(self.facts.items())).encode())

    def _add_facts(self) -> None:
        for topic, text in self.facts.items():
            self.docs.append({"text": text, "source": "fact", "topic": topic,
                              "topic_terms": set(terms(topic))})

    def _add_corpus(self, path: str, limit: int) -> None:
        text = open(path, encoding="utf-8").read()
        chunks = re.split(r"(?<=[.!?])\s+", text)
        picked = 0
        step = max(1, len(chunks) // (limit * 2))
        for i in range(0, len(chunks), step):
            s = chunks[i].strip().replace("\n", " ")
            if 45 <= len(s) <= 260 and s.count(".") <= 4 and "«" not in s:
                self.docs.append({"text": s, "source": "corpus"})
                picked += 1
                if picked >= limit:
                    break

    def _build(self) -> None:
        df: Counter = Counter()
        for d in self.docs:
            d["terms"] = terms(d["text"])
            df.update(set(d["terms"]))
        n = max(1, len(self.docs))
        self.idf = {t: math.log((n + 1) / (c + 0.5)) for t, c in df.items()}
        for d in self.docs:
            tf = Counter(d["terms"])
            vec = {}
            for t, c in tf.items():
                if t not in self.idf:
                    continue
                w = (1 + math.log(c)) * self.idf[t]
                if w > 0:
                    vec[t] = w
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            d["vec"] = {t: v / norm for t, v in vec.items()}

    def search_facts(self, query: str) -> tuple[float, dict] | None:
        """Поиск только по 40 фактам: приоритет — совпадение темы вопроса."""
        q = terms(normalize_query(query) or query)
        if not q:
            return None
        qset, best = set(q), None
        for d in self.docs:
            if d["source"] != "fact":
                continue
            score = sum(d["vec"].get(t, 0.0) for t in qset)
            if root_hit(d.get("topic_terms", set()), qset):
                score += 1.0
            elif score < 0.6:
                continue
            if best is None or score > best[0]:
                best = (score, d)
        return best

    def search(self, query: str, k: int = 8) -> list[tuple[float, dict]]:
        q = terms(normalize_query(query) or query)
        if not q:
            return []
        qtf = Counter(q)
        qvec = {}
        for t, c in qtf.items():
            if t in self.idf:
                qvec[t] = (1 + math.log(c)) * self.idf[t]
        qn = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        scored = []
        for d in self.docs:
            s = 0.0
            for t, w in qvec.items():
                dw = d["vec"].get(t)
                if dw:
                    s += w * dw
            if s > 0:
                # чуть-чуть бонуса точным вхождениям слов запроса
                low = d["text"].lower()
                s += 0.06 * sum(1 for t in set(q) if len(t) > 4 and t in low)
                if d.get("source") == "fact":
                    s *= 1.35          # короткие точные определения важнее цитат
                    if d.get("topic_terms", set()) & set(q):
                        s *= 2.4       # о чём спросили — про то и отвечаем
                scored.append((s / qn, d))
        scored.sort(key=lambda x: -x[0])
        return scored[:k]
