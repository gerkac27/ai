"""Мозг Нейры: маршрутизация запроса и сборка ответа.

Схема ответа:
    текст → (правила) → (классификатор намерений) → навык
                                                  ├─ калькулятор / время / память
                                                  ├─ поиск по знаниям (TF-IDF)
                                                  └─ своя языковая модель (генерация)

Нейросеть здесь не «обёртка над чужим API»: и классификатор, и генератор — свои
веса, обученные в этом репозитории.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import random
import re
import time

import numpy as np

from .facts import FACTS
from .homework import looks_like_homework, solve_homework
from .intent import IntentModel
from .model import GPT
from .skills import (KnowledgeBase, Memory, calculate, looks_like_math,
                     normalize_query, now_line, root_hit, roots_overlap, same_root,
                     stem, terms)
from .tokenizer import BPETokenizer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

GREET = ["Привет! Я Нейра — маленькая ИИ, которую обучили прямо в этом репозитории.",
         "Привет. На связи Нейра: своя модель, свой токенизатор, свой сервер.",
         "Здравствуй! Готова поговорить — только учти, я небольшая модель, а не ChatGPT."]
HOW = ["У меня всё ровно: параметры на месте, лосс не растёт.", "Всё хорошо — я как раз дремала между запросами.",
       "Отлично: только что посчитала градиент и ничего не сломалось."]
CAPS = ("Я умею: делать домашку (решаю уравнения и примеры по шагам, разбираю "
        "сочинения, эссе, задачи и доклады — с планом и критериями), считать примеры, "
        "говорить время и дату, искать в своих знаниях (факты + книги из корпуса), "
        "сочинять текст своей языковой моделью и запоминать то, что ты просишь. "
        "Всё это работает локально, без обращения к внешним сервисам.")
THANKS = ["Пожалуйста! Рада, что пригодилось.", "Не за что — для этого я и обучена.",
          "Всегда пожалуйста. Спрашивай ещё."]
FAREWELL = ["До встречи! Буду тут, когда вернёшься.", "Пока! Модель останется в памяти.",
            "До связи. Приходи ещё — я никуда не денусь."]
PRAISE = ["Спасибо! Мне приятно — это мои веса стараются.", "Рада! Значит, обучение было не зря.",
          "Спасибо на добром слове."]
INSULT = ["Бывает. Я небольшая модель и правда ошибаюсь — скажи, что было не так, и я попробую иначе.",
          "Понимаю. Я не ChatGPT: у меня 2,2 млн параметров, зато всё своё. Давай попробуем ещё раз.",
          "Не обижаюсь — у меня нет чувств. Но ответ можно улучшить: переформулируй запрос."]
YES = ["Хорошо.", "Принято.", "Договорились."]
NO = ["Хорошо, не буду.", "Как скажешь.", "Поняла, отменяю."]
JOKES = [
    "Программист заходит в бар, заказывает пиво, и ещё одно пиво, и ещё одно — "
    "потом смотрит на пустой стакан и говорит: «Надо было ставить точку останова».",
    "Нейросеть приходит к врачу: «Доктор, у меня всё болит». Врач: «Покажите примеры». "
    "Нейросеть: «У меня нет примеров». Врач: «Тогда у вас переобучение, а не боль».",
    "— Как называется страх перед нейросетями? — Нейрозность.",
    "Модель спрашивают: сколько будет два плюс два? Она отвечает: «Скорее всего, четыре». "
    "— Почему скорее всего? — Потому что я предсказываю токены, а не считаю.",
    "Оптимизатор приходит в спортзал. Тренер: «Ваша цель?» — «Уменьшить loss». "
    "Тренер: «Тогда бегите по градиенту».",
    "— Почему твоя модель так мало знает? — Её учили на девяти мегабайтах Толстого, "
    "а не на всём интернете.",
    "Два токена встречаются в коридоре. Один: «Ты чего такой разбитый?» — "
    "«Меня в BPE склеили с пробелом».",
    "Совесть — это когда ты обучил модель на тестовой выборке и потом всю ночь не спишь.",
]
NO_KNOWLEDGE = ("Этого в моих знаниях нет, а выдумывать я не хочу. Я знаю 101 факт "
                "(литература, нейросети, базовые понятия) и корпус русской прозы — "
                "спроси про это или попроси что-нибудь сочинить.")
HELP = ["Расскажи, что именно не получается — разберём по шагам.",
        "Давай по порядку: в чём задача и что уже пробовал?"]


# слова, с которых нормально начинается фраза — чтобы затравка не была обрывком
OPENERS = set("""он она оно они я мы ты вы все всё это тот та там тут когда потом теперь
вдруг между как что кто где если но а и в на за из от с со по у к о об до при для
под над без через после перед около возле ещё еще уже лишь только разве даже""".split())


def _pick(items: list[str]) -> str:
    return random.choice(items)


def _clean_generation(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    # обрезаем до последней законченной фразы
    m = list(re.finditer(r"[.!?…](?=\s|$)", text))
    if m and m[-1].end() < len(text) - 1:
        text = text[: m[-1].end()]
    if text:
        text = text[0].upper() + text[1:]
    return text


class Neyra:
    def __init__(self, root: str = ROOT, load_lm: bool = True):
        self.root = root
        self.tok = BPETokenizer.load(self._p("weights/tokenizer.json"))
        self.intent: IntentModel | None = None
        p = self._p("weights/intent.npz")
        if os.path.exists(p):
            self.intent = IntentModel.load(p)
        self.memory = Memory(self._p("data/memory.json"))
        t0 = time.time()
        self.kb = KnowledgeBase(FACTS, self._p("data/corpus.txt"),
                                self._p("data/kb_cache.pkl"))
        self.kb_ms = (time.time() - t0) * 1000
        self.freq: dict[str, int] = {}
        self.lexicon: set[str] = self._build_lexicon()
        self.lm: GPT | None = None
        self.lm_meta: dict = {}
        self._lm_path: str | None = None
        self._lm_mtime: float = 0.0
        self._reload_checked: float = 0.0
        if load_lm:
            self._load_lm()
        self.history: list[dict] = []
        self.rng = np.random.default_rng()
        self.banned = self._build_ban_mask()

    def _build_ban_mask(self) -> np.ndarray:
        """Ограниченное декодирование: запрещаем токены с цифрами, латиницей и
        прочей служебной мешаниной. Корпус — старые книги с комментариями и годами,
        без запрета модель охотно выплёвывает «1830 году» посреди фразы."""
        if self.lm is None:
            return np.zeros(0, dtype=np.int64)
        allowed = set("абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
                      " .,!?;:—-()\n\t")
        ban = []
        for tid in range(self.tok.vocab_size):
            txt = self.tok.token_text(tid)
            if any(ch not in allowed for ch in txt):
                ban.append(tid)
        return np.array(ban, dtype=np.int64)

    def _p(self, rel: str) -> str:
        return os.path.join(self.root, rel)

    def _load_lm(self) -> None:
        # файл весов может дописываться прямо во время обучения — пробуем ещё раз
        for attempt in range(3):
            for name in ("weights/lm.npz.best.npz", "weights/lm.npz"):
                p = self._p(name)
                if os.path.exists(p) and os.path.exists(p + ".json"):
                    try:
                        lm = GPT.load(p)
                        if lm.vocab_size != self.tok.vocab_size:
                            # веса от другого словаря: молча выдавать кашу нельзя
                            print(f"! {name}: словарь модели {lm.vocab_size}, "
                                  f"а токенизатор {self.tok.vocab_size} — "
                                  f"веса пропущены, переобучите модель", flush=True)
                            continue
                        self.lm = lm
                        self.lm_meta = getattr(self.lm, "meta", {})
                        self.lm_meta["file"] = name
                        self._lm_path = p
                        self._lm_mtime = os.path.getmtime(p)
                        self.banned = self._build_ban_mask()
                        return
                    except Exception:
                        continue
            time.sleep(1.5)

    def _build_lexicon(self) -> set[str]:
        """Словарь словоформ из корпуса: нужен, чтобы отличать настоящие слова
        от выдуманных вроде «бекторых». Заодно копим частоты: живая проза состоит
        из частых слов, а «каша» — из редких обрывков. Считается один раз и кэшируется."""
        cache = self._p("data/lexicon.pkl")
        corpus = self._p("data/corpus.txt")
        stamp = os.path.getmtime(corpus) if os.path.exists(corpus) else 0
        if os.path.exists(cache):
            try:
                data = pickle.load(open(cache, "rb"))
                if abs(data.get("stamp", 0) - stamp) < 1 and "freq" in data:
                    self.freq = data["freq"]
                    return data["words"]
            except Exception:
                pass
        if not os.path.exists(corpus):
            return set()
        from collections import Counter
        cnt = Counter(w.lower() for w in re.findall(r"[А-Яа-яЁё]{2,}",
                                                   open(corpus, encoding="utf-8").read()))
        words = {w for w, c in cnt.items() if c >= 3}
        # частоты — только для слов, которые модель вообще может выдать
        self.freq = {w: c for w, c in cnt.items() if c >= 10}
        try:
            pickle.dump({"stamp": stamp, "words": words, "freq": self.freq},
                        open(cache, "wb"))
        except Exception:
            pass
        return words

    def maybe_reload(self, min_interval: float = 4.0) -> bool:
        """Подхватить свежие веса, пока идёт обучение, не перезапуская сервер."""
        now = time.time()
        if now - self._reload_checked < min_interval or not self._lm_path:
            return False
        self._reload_checked = now
        try:
            mtime = os.path.getmtime(self._lm_path)
        except OSError:
            return False
        if mtime <= self._lm_mtime:
            return False
        try:
            fresh = GPT.load(self._lm_path)
        except Exception:
            return False
        self.lm, self.lm_meta = fresh, getattr(fresh, "meta", {})
        self._lm_mtime = mtime
        self.banned = self._build_ban_mask()
        return True

    # ------------------------------------------------------------------ статистика
    def stats(self) -> dict:
        curve = []
        lp = self._p("logs/train.jsonl")
        if os.path.exists(lp):
            for line in open(lp, encoding="utf-8"):
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if "ema" in rec:
                    curve.append({"step": rec["step"], "loss": rec["ema"]})
        if len(curve) > 400:
            curve = curve[:: len(curve) // 400 + 1]
        params = self.lm.num_params() if self.lm else 0
        corpus_chars = 0
        cp = self._p("data/corpus.txt")
        if os.path.exists(cp):
            corpus_chars = os.path.getsize(cp)
        return {
            "name": "Нейра",
            "params": params,
            "vocab": self.tok.vocab_size,
            "layers": self.lm.n_layers if self.lm else 0,
            "d_model": self.lm.d_model if self.lm else 0,
            "heads": self.lm.n_heads if self.lm else 0,
            "ctx": self.lm.ctx if self.lm else 0,
            "steps": int(self.lm_meta.get("steps", 0)),
            "val_loss": round(float(self.lm_meta.get("best_val", 0) or 0), 3),
            "corpus_mb": round(corpus_chars / 1e6, 2),
            "kb_docs": len(self.kb.docs),
            "intents": len(self.intent.classes) if self.intent else 0,
            "loss_curve": curve,
            "lm_ready": self.lm is not None,
        }

    def about_training(self) -> str:
        s = self.stats()
        return (f"Меня собрали с нуля в этом репозитории. Языковая модель — мой собственный "
                f"трансформер на NumPy: {s['params']:,} параметров, {s['layers']} слоя, "
                f"d_model={s['d_model']}, {s['heads']} головы внимания, контекст {s['ctx']} "
                f"токенов, словарь {s['vocab']} BPE-токенов (токенизатор тоже свой). "
                f"Училась на {s['corpus_mb']} МБ русской прозы и поэзии, сделала {s['steps']:,} "
                f"шагов градиентного спуска, лучший val loss {s['val_loss']}. "
                f"Backprop и AdamW написаны вручную, обучение проверено численной проверкой "
                f"градиентов. Понимание намерений — отдельная маленькая сеть на "
                f"{s['intents']} классов, знания — поиск по {s['kb_docs']:,} фрагментам. "
                f"Никаких внешних API: сервер, интерфейс и вся математика работают локально.")

    # ------------------------------------------------------------------ ответ
    def handle(self, text: str, stream: bool = False) -> dict:
        t0 = time.time()
        self._stream = stream
        text = (text or "").strip()
        if not text:
            return self._out("Напиши что-нибудь — я тут.", "empty", 1.0, "навык")
        low = text.lower()

        pred, conf, dist = ("knowledge", 0.0, {})
        if self.intent is not None and len(text) > 2:
            pred, conf, dist = self.intent.predict(text)

        # ── 1. жёсткие правила (они надёжнее сети на узких задачах)
        if re.search(r"\b(запомни|запиши|сохрани в память|не забудь)\b", low):
            body = re.sub(r"^.*?\b(запомни|запиши|сохрани в память|не забудь)\b[,\s:]*", "",
                          text, flags=re.I).strip(" .,!")
            body = re.sub(r"^(что|о том, что|про то, что)\s+", "", body, flags=re.I).strip(" .,!")
            if not body:
                body = re.sub(r"\b(запомни|запиши|сохрани в память|не забудь)\b[,\s:]*", "",
                              text, flags=re.I).strip(" .,!")
            self.memory.store(body or text)
            name = (f" Заодно запомнила имя: {self.memory.name}."
                    if self.memory.name else "")
            return self._out(f"Запомнила: «{body}».{name} Спросишь — вспомню.",
                             "memory_store", 1.0, "навык", t0)

        m = re.search(r"меня зовут\s+([А-ЯЁA-Z]?[а-яёa-z\-]+)", text, re.I)
        if m and conf < 0.9:
            self.memory.store(f"меня зовут {m.group(1)}")
            return self._out(f"Приятно познакомиться, {m.group(1).capitalize()}! "
                             f"Записала в память.", "memory_store", 1.0, "навык", t0)

        if re.match(r"^(ничего\s+)?не\s+пон(ял|яла|ят|имаю)|^не\s+понятно$|^в\s+смысле\b|"
                    r"^что\?$|^это\s+не\s+то$|^что\s+ты\s+нес[её]шь|^бред$", low):
            return self._out(
                "Похоже, я ушла не туда. Скажи проще — например «что такое кот», "
                "«сколько будет 25*4» или «сочини строчку про дождь». "
                "Моя сильная часть — домашка, счёт, знания и память; "
                "текст я сочиняю пока черновой.", "clarify", 1.0, "честно", t0)

        if looks_like_homework(text) and not re.search(r"\b(код|программ|скрипт)\b", low):
            try:
                hw = solve_homework(text, kb=self.kb)
            except Exception:
                hw = None
            if hw:
                return self._out(hw, "homework", max(conf, 0.75), "навык", t0)

        if looks_like_math(text):
            res = calculate(text)
            if res:
                val, expr = res.split("  —  ")
                return self._out(f"Получается {val}.", "math", 1.0, "навык", t0,
                                 detail=expr)

        if pred == "timedate" or re.search(r"\b(который час|сколько времени|какая дата|"
                                          r"какое сегодня число|какой день недели)\b", low):
            return self._out(now_line(), "timedate", 1.0, "навык", t0)

        if pred == "memory_recall" and conf >= 0.22:
            return self._out(self.memory.recall(), "memory_recall", conf, "память", t0)

        asks_about_self = re.search(
            r"(тво[яию]|у тебя|тебе|ты)\b.{0,24}\b(параметр|трансформер|архитектур|модел|"
            r"обучен|обучал|вес|слой|голов|токенизатор|лосс|loss|словар)", low) or \
            re.search(r"\b(на чём|как) (ты )?(обучен|обучал|учил)", low) or \
            re.search(r"\bсколько (у тебя )?параметр", low) or \
            re.search(r"\bкак (ты )?(устроен|сделан|работает изнутри)", low)
        if pred == "about_training" and asks_about_self:
            return self._out(self.about_training(), "about_training", 1.0, "факты", t0)

        # ── код я не пишу: честно и сразу
        if re.search(r"\b(напиши|сделай|сгенерируй|покажи)\b.{0,24}"
                     r"\b(код|программ|скрипт|функци|сайт|телеграм|бота)\b", low):
            return self._out(
                "Код я не пишу: моя модель обучена на русской литературе, а не на "
                "программировании. Зато я считаю примеры, ищу в своих знаниях, "
                "запоминаю факты и сочиняю текст. Могу объяснить термин или подсказать идею.",
                "capabilities", conf, "честно", t0)

        # ── поиск по знаниям считаем заранее: он нужен нескольким ветвям
        hits = self.kb.search(text, k=8)
        qterms = set(terms(normalize_query(text) or text))
        fact_hit = self.kb.search_facts(text)
        overlap_only = bool(fact_hit and root_hit(
            fact_hit[1].get("topic_terms", set()), qterms))

        # короткая вежливость («привет», «спасибо») — это точно не вопрос о знаниях
        if (len(text.split()) <= 3 and conf >= 0.7 and pred in
                ("greeting", "farewell", "thanks", "praise", "how_are_you")):
            canned = {"greeting": GREET, "farewell": FAREWELL, "thanks": THANKS,
                      "praise": PRAISE, "how_are_you": HOW}[pred]
            return self._out(_pick(canned), pred, conf, "навык", t0)

        definition_q = re.search(r"что такое|кто так|что значит|объясни|"
                                 r"дай определение|расскажи (про|о|об)\b", low)
        wants_gen = pred == "generate" and conf >= 0.35 and not definition_q
        if wants_gen:
            return self._compose(text, conf, t0)

        chat_ok = conf >= 0.30          # ниже порога — не угадываем, а ищем знания

        # прямой вопрос про известный факт важнее болтовни
        if fact_hit and overlap_only:
            return self._knowledge_answer(text, hits, "knowledge", max(conf, 0.6), t0)

        if pred == "who_are_you" and chat_ok:
            s = self.stats()
            return self._out(
                f"Я Нейра — небольшая ИИ, написанная и обученная здесь: "
                f"{s['params']:,} параметров своей языковой модели, свой токенизатор, "
                f"свой сервер. Не обёртка над чужим API — всё считается локально.",
                "who_are_you", conf, "факты", t0)

        if pred == "how_are_you" and chat_ok:
            return self._out(_pick(HOW), "how_are_you", conf, "навык", t0)
        if pred == "greeting" and chat_ok:
            return self._out(_pick(GREET), "greeting", conf, "навык", t0)
        if pred == "farewell" and chat_ok:
            return self._out(_pick(FAREWELL), "farewell", conf, "навык", t0)
        if pred == "thanks" and chat_ok:
            return self._out(_pick(THANKS), "thanks", conf, "навык", t0)
        if pred == "praise" and chat_ok:
            return self._out(_pick(PRAISE), "praise", conf, "навык", t0)
        if pred == "insult" and chat_ok:
            return self._out(_pick(INSULT), "insult", conf, "навык", t0)
        if pred == "joke" and chat_ok:
            return self._out(_pick(JOKES), "joke", conf, "навык", t0)
        if pred == "capabilities" and chat_ok:
            return self._out(CAPS, "capabilities", conf, "факты", t0)
        if pred == "yes" and chat_ok:
            return self._out(_pick(YES), "yes", conf, "навык", t0)
        if pred == "no" and chat_ok:
            return self._out(_pick(NO), "no", conf, "навык", t0)
        if pred == "help_me" and chat_ok:
            hint = ""
            if hits and hits[0][0] > 0.2 and hits[0][1]["source"] == "fact":
                hint = " Из моих знаний по теме: " + hits[0][1]["text"]
            return self._out(_pick(HELP) + hint, "help_me", conf, "навык", t0)

        if fact_hit:
            return self._knowledge_answer(text, hits, "knowledge", max(conf, 0.6), t0)

        if pred == "generate" and conf >= 0.22:
            return self._compose(text, conf, t0)

        if hits and hits[0][0] >= 0.16:
            return self._knowledge_answer(text, hits, "knowledge", max(conf, 0.6), t0)

        # вопрос, ответа на который у меня нет: честность важнее красивой фразы
        question_like = re.search(
            r"\b(кто|что|где|когда|почему|зачем|сколько|какой|какая|какие|чей|чья)\b",
            low) and len(text) < 100
        if question_like:
            return self._out(NO_KNOWLEDGE, "knowledge", conf, "честно", t0)

        # ничего не нашли: честно говорим и сочиняем
        return self._compose(text, conf, t0, unsure=True)

    # ------------------------------------------------------------------ ветки
    def _knowledge_answer(self, text: str, hits, intent: str, conf: float, t0: float) -> dict:
        fact = self.kb.search_facts(text)
        qterms = set(terms(normalize_query(text) or text))
        if fact and not roots_overlap(fact[1].get("topic_terms", set()), qterms) \
                and fact[0] < 0.6:
            fact = None
        quote = next((h for h in hits if h[1]["source"] == "corpus"
                      and h[0] > (0.34 if fact else 0.12)), None)
        parts = []
        if fact:
            parts.append(fact[1]["text"])
        if quote:
            q = quote[1]["text"]
            parts.append(("Из книг, которые я читала: «" + q + "»")
                         if fact else ("Вот что встречается в моём корпусе: «" + q + "»"))
        if not parts:
            return self._compose(text, conf, t0, unsure=True)
        question_like = re.search(r"\b(кто|что|где|когда|почему|зачем|сколько|какой|какая|"
                                  r"какие|чей|чья|как зовут)\b", text.lower())
        if question_like and not fact and quote:
            parts = [("Точного ответа у меня нет — в знаниях только книги. "
                      "Вот что встречается в корпусе: «" + quote[1]["text"] + "»")]
        detail = f" tf-idf: {hits[0][0]:.2f}"
        return self._out("\n\n".join(parts), intent, max(conf, 0.5),
                         "знания", t0, detail=detail)

    def _score(self, text: str) -> float:
        """Оценка качества продолжения. Маленькая модель любит зацикливаться на
        именах героев и репликах-ярлыках («Паратов. Кнуров.»), а по вероятности
        самой модели такой мусор как раз самый «правдоподобный». Поэтому считаем
        не только вероятность, но и признаки живой прозы."""
        letters = [c for c in text if c.isalpha()]
        if len(letters) < 40:
            return -10.0
        cyr = sum(1 for c in letters if "а" <= c.lower() <= "я" or c.lower() == "ё")
        words = [w for w in re.split(r"[^\wа-яёА-ЯЁ]+", text) if w]
        if len(words) < 8:
            return -10.0
        score = 2.2 * (cyr / len(letters))                      # кириллица
        avg = sum(len(w) for w in words) / len(words)
        score += 0.5 if 3.0 <= avg <= 7.5 else -0.5             # длина слов

        # реплики-ярлыки «Имя.» — главный признак драматургического мусора
        labels = len(re.findall(r"(?:^|[\s.!?—])[А-ЯЁ][а-яё]{2,}\.\s", text))
        score -= 1.5 * min(labels, 4)

        # разнообразие: живого текста не бывает из трёх слов по кругу
        uniq = len({w.lower() for w in words}) / len(words)
        score += 1.2 * (uniq - 0.45)

        # повторы одинаковых имён с большой буквы
        caps = [w for w in words if w[:1].isupper()]
        if caps:
            score -= 0.8 * (1 - len(set(caps)) / len(caps))

        score += 0.3 if text.rstrip()[-1:] in ".!?…" else -0.2
        score -= 0.4 * (text.count(",") > len(words) * 0.35)
        score -= 0.8 * (len(re.findall(r"[A-Za-z]", text)) / max(len(letters), 1))
        score -= 0.8 * (sum(ch.isdigit() for ch in text) / max(len(text), 1))

        # настоящие ли это слова: выдуманные формы — главный признак недоученности
        if self.lexicon:
            known = sum(1 for w in words if w.lower() in self.lexicon)
            unknown = 1.0 - known / len(words)
            score -= 3.2 * unknown

        # частота слов: «и в не что он» — это проза, «кавалерху плотамье» — нет
        if self.freq:
            logs = [math.log10(1 + self.freq.get(w.lower(), 0)) for w in words]
            score += 0.9 * (sum(logs) / len(logs) - 1.4)

        # фраза, оборванная на запятой или предлоге, — плохой финал
        tail_word = words[-1].lower() if words else ""
        if text.rstrip().endswith((",", "—", "-", ":", ";")) or tail_word in (
                "и", "в", "на", "с", "к", "по", "из", "от", "что", "как", "но", "а"):
            score -= 0.45
        return score

    def _compose(self, text: str, conf: float, t0: float, unsure: bool = False) -> dict:
        verse = bool(re.search(r"стих|четверостиш|поэз|рифм", text.lower()))
        if getattr(self, "_stream", False):
            head = ("Точного ответа у меня в знаниях нет — я маленькая модель и не знаю "
                    "всего. Вот что я могу сочинить по этому поводу:\n\n") if unsure else ""
            ms = round((time.time() - t0) * 1000, 1)
            return {"reply": head, "prefix": head, "intent": "generate", "confidence":
                    round(float(conf), 3), "source": "нейросеть", "ms": ms,
                    "detail": "стрим токенов", "generated": True, "stream": True,
                    "verse": verse}
        if self.lm is None:
            return self._out("Моя языковая модель ещё обучается — загляни чуть позже.",
                             "generate", conf, "нет модели", t0)
        topic = None
        m = re.search(r"\bпро\s+([а-яё\- ]{3,24})", text.lower())
        if m:
            topic = m.group(1).strip()
        seed, max_new, from_corpus = self._seed_for(topic, verse)
        # best-of-N: маленькая модель даёт большой разброс, поэтому генерируем
        # несколько вариантов и оставляем тот, что и модель, и эвристика считают лучше
        best, best_score = "", -1e9
        for i in range(3):
            ids, new = self._generate_tokens(
                seed, max_new=max_new,
                temperature=(0.72 if verse else 0.62) + 0.09 * i)
            if not new:
                continue
            cand = _clean_generation("".join(self._text_deltas(iter(new))))
            sc = self._avg_logprob(ids + new) + 0.9 * self._score(cand)
            if sc > best_score:
                best, best_score = cand, sc
        body = best
        head = ""
        if unsure:
            head = ("Точного ответа у меня в знаниях нет — я маленькая модель и не знаю "
                    "всего. Вот что я могу сочинить по этому поводу:\n\n")
        how = "начало взято из книг, которые я читала" if from_corpus else "затравка моя"
        tail = (f"\n\n— Проба в стихах: {how}, продолжение — моя модель."
                if verse else f"\n\n— Черновик: {how}, продолжение — моя модель.")
        tail += (" Модель маленькая (2,2 млн параметров, два ядра CPU), "
                 "поэтому связность такая, какая есть.")
        return self._out(head + body + tail, "generate", conf, "нейросеть", t0, gen=True)

    def _seed_for(self, topic: str | None, verse: bool) -> tuple[str, int, bool]:
        """Начало для генерации. Если есть тема — берём настоящую фразу из корпуса
        про эту тему: модели гораздо легче продолжать живой текст, чем холодный старт."""
        if topic:
            t = topic.split(" ")[0]
            try:
                hits = self.kb.search(t, k=8)
            except Exception:
                hits = []
            troot = stem(t)
            for score, doc in hits:
                if doc["source"] != "corpus" or score < 0.2:
                    continue
                sentence = doc["text"].strip()
                words = sentence.split()
                if len(words) < 6 or len(sentence) < 55:
                    continue
                # в затравке должна реально встречаться тема
                if not any(same_root(stem(w.strip(".,;:!?—-«»\"'")), troot)
                           for w in words if len(w) > 3):
                    continue
                if re.search(r"\d", " ".join(words[:6])) or words[0].startswith("«"):
                    continue
                if not re.match(r"^[А-ЯЁа-яёA-Za-z]", words[0]) or len(words[0]) < 3:
                    continue
                # начало фразы — обычное слово, а не обрывок в косвенном падеже
                if words[0].lower().strip(".,!?") not in OPENERS:
                    continue
                head = " ".join(words[:5]).rstrip(",;:—-")
                head = head[0].upper() + head[1:]
                if head.count("—") or head.count("?"):
                    continue
                return head + " ", 60 if verse else 85, True
            return ((f"{t.capitalize()},", 55, False) if verse
                    else (f"{t.capitalize()}.", 80, False))
        return ((("И вот опять", 55, False) if verse
                 else ("Утро было тихое, и", 80, False)))

    # ------------------------------------------------------------------ генерация
    def _text_deltas(self, token_iter):
        """Склеиваем токены в байты и отдаём только корректный UTF-8.
        Байтовый BPE может разрезать символ между токенами — поэтому декодируем
        накопленный буфер и выдаём приращение текста."""
        raw = b""
        prev = ""
        for t in token_iter:
            raw += self.tok.token_bytes(t)
            text = raw.decode("utf-8", "ignore")
            if len(text) > len(prev):
                yield text[len(prev):]
                prev = text

    def _generate_tokens(self, seed: str, max_new: int = 120,
                         temperature: float = 0.85) -> tuple[list[int], list[int]]:
        ids = self.tok.encode(seed)
        if not ids:
            return [], []
        out = list(ids)
        for t in self.lm.generate(np.array(ids, dtype=np.int32), max_new=max_new,
                                  temperature=temperature, top_k=28, top_p=0.92,
                                  repetition=1.3, rng=self.rng, banned=self.banned):
            out.append(t)
        return ids, out[len(ids):]

    def generate_sync(self, seed: str, max_new: int = 120, temperature: float = 0.85) -> str:
        _, new = self._generate_tokens(seed, max_new, temperature)
        return "".join(self._text_deltas(iter(new)))

    def _avg_logprob(self, seq: list[int]) -> float:
        """Средняя лог-вероятность, которую модель сама даёт своему же тексту.
        Кандидаты с более связным продолжением обычно получают её выше."""
        seq = seq[-self.lm.ctx:]
        x = np.array(seq, dtype=np.int32)[None, :]
        _, logits, _ = self.lm.forward(x)
        logits = logits[0].astype(np.float64)
        logits -= logits.max(-1, keepdims=True)
        logp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
        start = max(0, len(seq) - 64)
        idx = np.array(seq[start:], dtype=np.int32)
        vals = logp[np.arange(start, len(seq)) - 1, idx] if start > 0 else logp[0, idx]
        return float(np.mean(vals)) if len(vals) else -10.0

    def generate_stream(self, user_text: str, max_new: int = 120):
        """Генератор кусков текста для SSE: выдаёт по мере появления токенов."""
        verse = bool(re.search(r"стих|четверостиш|поэз|рифм", user_text.lower()))
        m = re.search(r"\bпро\s+([а-яё\- ]{3,24})", user_text.lower())
        seed, n, _ = self._seed_for(m.group(1).strip() if m else None, verse)
        ids = self.tok.encode(seed)
        yield json.dumps({"seed": seed})
        buf = ""
        last = time.time()
        gen = self.lm.generate(np.array(ids, dtype=np.int32), max_new=max_new,
                               temperature=0.72 if verse else 0.62, top_k=28,
                               top_p=0.92, repetition=1.3, rng=self.rng,
                               banned=self.banned)
        for piece in self._text_deltas(gen):
            buf += piece
            if len(buf) >= 3 or (time.time() - last) > 0.25:
                yield json.dumps({"text": buf})
                buf = ""
                last = time.time()
        if buf:
            yield json.dumps({"text": buf})
        yield json.dumps({"done": True})

    # ------------------------------------------------------------------ вывод
    def _out(self, reply: str, intent: str, conf: float, source: str, t0: float = 0.0,
             detail: str = "", gen: bool = False) -> dict:
        ms = round((time.time() - t0) * 1000, 1) if t0 else 0.0
        self.history.append({"q": reply, "intent": intent, "at": time.time()})
        self.history = self.history[-50:]
        return {"reply": reply, "intent": intent, "confidence": round(float(conf), 3),
                "source": source, "ms": ms, "detail": detail, "generated": gen}
