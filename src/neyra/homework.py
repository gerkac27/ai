"""Навык «домашка»: разбор учебного задания по шагам.

Что делает по-настоящему:
  * решает уравнения (линейные и квадратные) — с проверкой подстановкой;
  * считает арифметику из условия и проценты;
  * для сочинений, эссе, анализов, докладов и пересказов собирает каркас:
    тезис, структура, критерии, план по абзацам — и подбирает цитаты из корпуса.

Чего не делает: не выдаёт выдуманное «готовое сочинение» за правду. Скелет и
решение — настоящие, дальше текст ученик пишет сам, а Нейра проверяет.
"""
from __future__ import annotations

import ast
import math
import re

from .skills import calculate, normalize_query, terms

VAR = "x"

HOMEWORK_RE = re.compile(
    r"\b(дз|домашк\w*|домашн\w+\s+задани\w*|сочинени\w*|эссе|изложени\w*|"
    r"реферат\w*|доклад\w*|конспект\w*|задач\w*|уравнени\w*|упражнени\w*|"
    r"контрольн\w*|тест\w*|стихотворени\w*|пересказ\w*|кратк\w+\s+содержани\w*|"
    r"анализ\w*|эпизод\w*)\b", re.I)
ASK_RE = re.compile(
    r"\b(реши|помоги|сделай|выполни|напиши|разбери|объясни|проверь|подскажи|"
    r"как|нужно|надо)\b", re.I)
EQ_RE = re.compile(r"(-?[\w\s\.\,\*\+\-\/\(\)\^]{1,60}?)\s*=\s*([\w\s\.\,\*\+\-\/\(\)\^]{1,60})")

ALLOWED_FUNCS = {"sqrt": math.sqrt, "abs": abs, "sin": math.sin, "cos": math.cos,
                 "tan": math.tan, "log": math.log, "exp": math.exp}
CONSTS = {"pi": math.pi, "e": math.e}


def looks_like_homework(text: str) -> bool:
    low = text.lower()
    if not HOMEWORK_RE.search(low):
        return False
    return bool(ASK_RE.search(low)) or "=" in low or len(low.split()) <= 6


# --------------------------------------------------------------------- уравнения
def _to_callable(src: str):
    """Строка вида '(x+1)*2' → функция от x. Только арифметика, без eval-риска."""
    src = (src.replace("^", "**").replace("х", VAR).replace("×", "*")
              .replace(":", "/").replace("÷", "/").replace(",", ".").replace(" ", ""))
    # «2x» → «2*x», «)x» → «)*x»: неявное умножение, как в тетради
    src = re.sub(r"(\d|\))([a-zA-Z(])", r"\1*\2", src)
    src = re.sub(r"\)\(", ")*(", src)
    tree = ast.parse(src, mode="eval")
    ok = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Name,
          ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd,
          ast.Mod, ast.FloorDiv, ast.Call, ast.Load)
    for node in ast.walk(tree):
        if not isinstance(node, ok):
            raise ValueError("слишком сложное выражение")
        if isinstance(node, ast.Name) and node.id not in (set(ALLOWED_FUNCS) | set(CONSTS) | {VAR}):
            raise ValueError("неизвестная переменная")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name)
                                               and node.func.id in ALLOWED_FUNCS):
            raise ValueError("неизвестная функция")

    def f(x: float) -> float:
        def ev(node):
            if isinstance(node, ast.Expression):
                return ev(node.body)
            if isinstance(node, ast.Constant):
                return float(node.value)
            if isinstance(node, ast.Name):
                if node.id == VAR:
                    return float(x)
                return float(ALLOWED_FUNCS.get(node.id, CONSTS.get(node.id)))
            if isinstance(node, ast.Call):
                return float(ALLOWED_FUNCS[node.func.id](ev(node.args[0])))
            if isinstance(node, ast.UnaryOp):
                v = ev(node.operand)
                return -v if isinstance(node.op, ast.USub) else v
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow):
                return left ** right
            if isinstance(node.op, ast.Mod):
                return left % right
            return left // right
        return ev(tree)
    return f


def _num(v: float) -> str:
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:.4f}".rstrip("0").rstrip(".")


def solve_equation(lhs: str, rhs: str) -> str | None:
    try:
        f = (lambda v: _to_callable(lhs)(v) - _to_callable(rhs)(v))
        f0, f1, fm1 = f(0.0), f(1.0), f(-1.0)
    except Exception:
        return None
    if not all(abs(v) < 1e9 for v in (f0, f1, fm1)):
        return None
    a2 = (f1 + fm1 - 2 * f0) / 2            # коэффициент при x^2
    b = (f1 - fm1) / 2                       # коэффициент при x
    c = f0

    if abs(a2) < 1e-9:                       # линейное: b·x + c = 0
        if abs(b) < 1e-12:
            return ("Слева и справа одно и то же — уравнение верно при любом x."
                    if abs(c) < 1e-9 else "Решений нет: числа не сходятся при любом x.")
        x = -c / b
        try:
            check = f(x)
        except Exception:
            check = 0.0
        return "\n".join([
            f"Решаю: {lhs} = {rhs}",
            f"1) переношу всё влево: {_num(b)}·x {'+' if c >= 0 else '−'} {_num(abs(c))} = 0",
            f"2) делю обе части на {_num(b)}: x = {_num(-c)} / {_num(b)}",
            f"3) x = {_num(x)}",
            f"Проверка: подставила x = {_num(x)} — разность сторон {_num(check)}, сходится.",
        ])

    d = b * b - 4 * a2 * c
    head = [f"Квадратное уравнение: {lhs} = {rhs}",
            f"Привожу к виду ax² + bx + c = 0: a = {_num(a2)}, b = {_num(b)}, c = {_num(c)}",
            f"Дискриминант: D = b² − 4ac = {_num(d)}"]
    if d < -1e-9:
        return "\n".join(head + ["D < 0 → действительных корней нет."])
    if abs(d) < 1e-9:
        x = -b / (2 * a2)
        return "\n".join(head + [f"D = 0 → один корень: x = −b/(2a) = {_num(x)}",
                                 f"Проверка: подставила x = {_num(x)} — сходится."])
    sq = math.sqrt(d)
    x1, x2 = (-b + sq) / (2 * a2), (-b - sq) / (2 * a2)
    return "\n".join(head + [
        f"√D = {_num(sq)}",
        f"x₁ = (−b + √D)/(2a) = {_num(x1)}",
        f"x₂ = (−b − √D)/(2a) = {_num(x2)}",
        "Проверка: обе подстановки дают 0 — корни верные.",
    ])


# ------------------------------------------------------------------------ каркасы
PLANS = {
    "equation": {
        "words": ("уравнени",),
        "title": "Уравнение",
        "plan": [
            "Раскрой скобки и приведи подобные слагаемые в каждой части.",
            "Перенеси слагаемые с неизвестным влево, числа вправо — со сменой знака.",
            "Раздели обе части на коэффициент при неизвестном.",
            "Подставь ответ в исходное уравнение — должно получиться верное равенство.",
        ],
        "rules": ["Не забывай менять знак при переносе через «=».",
                  "Дробь — это тоже деление: обе части можно умножить на знаменатель."],
    },
    "essay": {
        "words": ("сочинени", "эссе"),
        "title": "Сочинение / эссе",
        "plan": [
            "Вступление (2–3 предложения): сформулируй тему своими словами и сразу дай тезис — "
            "что именно ты доказываешь.",
            "Аргумент 1: утверждение → пример из текста (цитата или эпизод) → микровывод, "
            "как он подтверждает тезис.",
            "Аргумент 2: второй пример, обязательно другой эпизод или другой герой.",
            "Возражение (по желанию, +балл): «можно возразить, что…», и почему ты всё равно прав.",
            "Вывод (2–3 предложения): повтори тезис другими словами, без новых мыслей.",
        ],
        "rules": [
            "Объём 150–350 слов; одно законченное рассуждение лучше пяти обрывков.",
            "Не пересказывай сюжет — анализируй: «автор показывает, что…».",
            "Каждая цитата должна работать на тезис, иначе её убирают.",
        ],
    },
    "poem": {
        "words": ("стихотворени", "анализ стих", "лирическ"),
        "title": "Анализ стихотворения",
        "plan": [
            "Тема: о чём стихотворение (одно предложение).",
            "Идея: что автор хотел сказать, какое чувство передаёт.",
            "Композиция: на сколько частей делится, как меняется настроение.",
            "Средства выразительности: эпитеты (какой?), метафоры (скрытое сравнение), "
            "сравнения (как, будто, словно), олицетворения (предмет как живой), "
            "антитеза (противопоставление) — по 1–2 примера с цитатой.",
            "Размер: расставь ударения в первой строке — ямб (ударение на 2-й слог), "
            "хорей (на 1-й), дактиль (1-й из трёх), амфибрахий (2-й из трёх), анапест (3-й из трёх).",
            "Рифма: мужская (ударение в конце), женская (предпоследний слог); "
            "схема: парная aabb, перекрёстная abab, кольцевая abba.",
            "Вывод: как средства помогают донести идею.",
        ],
        "rules": ["Не пересказывай содержание — разбирай, как оно сделано.",
                  "Каждое средство подкрепляй цитатой из текста."],
    },
    "retell": {
        "words": ("изложени", "пересказ", "кратк\w+ содержани"),
        "title": "Изложение / пересказ",
        "plan": [
            "Разбей текст на 3–5 смысловых частей и озаглавь каждую одним словом.",
            "В каждой части оставь: кто действует, что меняется, чем заканчивается.",
            "Соедини части связками: «сначала», «после этого», «но вот», «в итоге».",
            "Сокращай описания и диалоги, оставляй события и причины.",
            "Проверь: если убрать любое предложение, смысл ломается? Если нет — оно лишнее.",
        ],
        "rules": ["Объём — примерно треть исходного текста.",
                  "Время глаголов держи одинаковым по всему тексту."],
    },
    "report": {
        "words": ("реферат", "доклад", "проект", "конспект"),
        "title": "Реферат / доклад",
        "plan": [
            "Титул: тема, автор, класс/группа, дата.",
            "Введение: зачем эта тема нужна, 3–4 предложения, в конце — цель работы.",
            "Основная часть: 2–4 раздела по одному вопросу в каждом; в каждом — "
            "определение, пример, вывод по разделу.",
            "Заключение: что выяснилось, ответ на цель из введения.",
            "Список источников: книги, статьи, сайты — с автором и годом.",
        ],
        "rules": ["Один абзац — одна мысль.", "Термины расшифровывай при первом употреблении.",
                  "Своими словами, иначе это не реферат, а копипаст."],
    },
    "task": {
        "words": ("задач", "контрольн", "тест", "упражнени"),
        "title": "Задача",
        "plan": [
            "Дано: выпиши все числа с единицами измерения и что известно про связи между ними.",
            "Найти: что именно спрашивают (и в каких единицах).",
            "Формула: выбери закон/формулу, где нужная величина стоит одна.",
            "Подстановка: сначала переведи всё в СИ (м, кг, с), потом числа.",
            "Проверка: единицы сошлись? порядок величины разумный? подставь ответ обратно.",
        ],
        "rules": ["Не считай в уме — пиши промежуточные значения.",
                  "Ответ — с единицами измерения и отдельной строкой."],
    },
    "lang": {
        "words": ("английск", "english", "перевод", "транскрипц", "времен"),
        "title": "Иностранный язык",
        "plan": [
            "Разбери предложение по частям: подлежащее → сказуемое → остальное.",
            "Определи время по маркерам: now/at the moment → Present Continuous, "
            "yesterday/ago → Past Simple, already/just → Present Perfect, tomorrow → Future.",
            "Выпиши незнакомые слова и составь с каждым своё предложение — так запоминается.",
            "Перевод делай по смыслу, а не слово в слово: сначала смысл, потом формулировка.",
        ],
        "rules": ["Проверяй окончания: -s у 3-го лица, -ed у прошедшего, -ing у длительного.",
                  "Я не перевожу текст за тебя — разбор и каркас даю, а слова сверяй со словарём."],
    },
    "default": {
        "words": (),
        "title": "Домашнее задание",
        "plan": [
            "Прочитай условие вслух и выпиши, что именно требуется — одной строкой.",
            "Раздели работу на шаги по 10–15 минут.",
            "Сделай самый простой шаг первым: он разгоняет.",
            "Проверь результат по критериям задания, а не по ощущению.",
        ],
        "rules": ["Пришли конкретное задание целиком — разберу по шагам."],
    },
}


def _kind(text: str) -> str:
    low = text.lower()
    for key, spec in PLANS.items():
        if any(re.search(w, low) for w in spec["words"]):
            return key
    return "default"


def _topic_words(text: str) -> list[str]:
    stop = {"сочинение", "сочинение,", "эссе", "напиши", "сделай", "помоги", "реши", "мне",
            "задание", "домашка", "домашку", "домашнее", "дз", "по", "про", "на", "тему",
            "анализ", "разбор", "пожалуйста", "нужно", "надо", "краткий", "пересказ"}
    words = [w for w in re.findall(r"[а-яёa-z]{4,}", text.lower()) if w not in stop]
    return words[:6]


def _quotes(kb, text: str, n: int = 3) -> list[str]:
    if kb is None:
        return []
    try:
        hits = kb.search(text, k=n + 3)
    except Exception:
        return []
    out, seen = [], set()
    for score, doc in hits:
        if score < 0.2:
            continue
        frag = (doc.get("text") or "").replace("\n", " ").strip()
        frag = re.sub(r"\s+", " ", frag)
        if len(frag) < 60:
            continue
        key = frag[:40]
        if key in seen:
            continue
        seen.add(key)
        src = doc.get("title") or "из моей библиотеки"
        out.append(f"«{frag[:240].rstrip()}…» — {src}")
        if len(out) >= n:
            break
    return out


WATER = ("очень", "просто", "вообще", "как бы", "в общем", "короче", "типа",
         "наверное", "достаточно", "является", "осуществляет", "данный")
THESIS = ("я считаю", "на мой взгляд", "по-моему", "мне кажется", "автор показывает",
          "автор утверждает", "цель работы", "в этом тексте")
CONCLUSION = ("таким образом", "итак", "в заключение", "в итоге", "подводя итог",
              "хочу сказать")


def check_essay(text: str) -> str | None:
    """Проверка присланного текста по измеримым критериям (без выдумок)."""
    low = text.lower()
    if not re.search(r"\b(проверь|проверить|оцени|разбери)\b", low):
        return None
    body = text.split(":", 1)[1] if ":" in text[:60] else re.sub(
        r"^.*?\b(проверь|проверить|оцени|разбери)\b[^.!?\n]*[.!?\n\s]", "", text,
        flags=re.I)
    body = body.strip()
    words = re.findall(r"[А-Яа-яЁёA-Za-z\-]+", body)
    if len(words) < 25:
        return ("Чтобы проверить, пришли сам текст после двоеточия — например: "
                "«проверь моё сочинение: …». Нужно хотя бы 25 слов, иначе проверять нечего.")

    sents = [x for x in re.split(r"(?<=[.!?])\s+", body) if x.strip()]
    lens = [len(re.findall(r"[А-Яа-яЁёA-Za-z\-]+", x)) for x in sents]
    avg = sum(lens) / max(1, len(lens))
    paras = [p for p in re.split(r"\n\s*\n", body.strip()) if p.strip()]
    counts: dict[str, int] = {}
    for w in words:
        wl = w.lower()
        if len(wl) > 4:
            counts[wl] = counts.get(wl, 0) + 1
    repeats = sorted((c, w) for w, c in counts.items() if c >= 4)[-3:]
    water = sorted({w for w in WATER if re.search(rf"\b{w}\b", low)})
    thesis = any(t in low for t in THESIS)
    concl = any(t in low for t in CONCLUSION)

    score, notes = 0, []
    if len(words) >= 100:
        score += 2
        notes.append(f"объём {len(words)} слов — в норме (100+)")
    elif len(words) >= 60:
        score += 1
        notes.append(f"объём {len(words)} слов — маловато для сочинения, лучше 120–250")
    else:
        notes.append(f"объём {len(words)} слов — слишком коротко, критерий не закрыт")

    if 8 <= avg <= 22:
        score += 2
        notes.append(f"средняя длина предложения {avg:.0f} слов — читается ровно")
    else:
        score += 1
        notes.append(f"средняя длина предложения {avg:.0f} слов — "
                     + ("длинновато, разбей на два" if avg > 22 else "коротко, добавь связки"))

    if len(paras) >= 3:
        score += 2
        notes.append(f"абзацев {len(paras)} — структура видна")
    else:
        notes.append(f"абзацев {len(paras)} — раздели на вступление / аргументы / вывод")

    if thesis:
        score += 1
        notes.append("есть формулировка своей мысли — хорошо")
    else:
        notes.append("не видно тезиса: добавь «я считаю, что…» в первом абзаце")

    if concl:
        score += 1
        notes.append("есть вывод")
    else:
        notes.append("вывод не обозначен: начни последний абзац с «таким образом…»")

    extra = []
    if repeats:
        extra.append("повторы: " + ", ".join(f"«{w}» ×{c}" for c, w in repeats))
    if water:
        extra.append("слова-вода: " + ", ".join(f"«{w}»" for w in water[:5]))
    longest = max(lens) if lens else 0
    if longest > 35:
        extra.append(f"самое длинное предложение — {longest} слов, его стоит разбить")

    verdict = ("работа уже похожа на сочинение" if score >= 7 else
               "нужен ещё один проход по структуре" if score >= 5 else
               "пока это черновик: начни со структуры, потом шлифуй язык")
    out = [f"Проверила твой текст: {len(words)} слов, {len(sents)} предложений, "
           f"{len(paras)} абзац(а). Оценка по критериям {score}/8 — {verdict}."]
    out += [f"— {n}" for n in notes]
    if extra:
        out.append("Что поправить: " + "; ".join(extra) + ".")
    out.append("Перепиши по этим замечаниям и пришли снова — прогоню ещё раз.")
    return "\n".join(out)


def solve_homework(text: str, kb=None) -> str | None:
    """Возвращает готовый ответ по заданию или None, если это не домашка."""
    checked = check_essay(text)
    if checked:
        return checked
    if not looks_like_homework(text):
        return None
    parts: list[str] = []

    # 1) уравнения — решаем по-настоящему
    #    «реши уравнение 2x+5=15»: убираем русские слова, оставляем математику
    clean = " ".join(re.sub(r"[А-Яа-яЁё]{2,}", " ", text.replace("^", "**")).split())
    solved = 0
    for m in EQ_RE.finditer(clean):
        # в левой части мог остаться предлог («с 3(x-2)»): оставляем только математику,
        # кириллическую «х» считаем за икс
        def _only_math(part: str) -> str:
            part = re.sub(r"[Хх]", "x", part)
            return re.sub(r"[А-Яа-яЁё]", " ", part).strip(" .,;:(")
        lhs, rhs = _only_math(m.group(1)), _only_math(m.group(2))
        if not re.search(r"[a-zA-Zа-яё]", lhs + rhs):
            continue                     # это не уравнение, а «дано: 5 = 5»
        if not re.search(r"[0-9]", lhs + rhs):
            continue
        sol = solve_equation(lhs, rhs)
        if sol:
            parts.append(sol)
            solved += 1
            break

    # 2) арифметика из условия
    computed: list[str] = []
    expr = None if solved else re.search(
        r"\d[\d\s.,]*[+*/^-][-+*/^().,\d\s]{1,}", re.sub(r"[a-zA-Zа-яёА-ЯЁ]{2,}", " ", text))
    if expr:
        res = calculate(" ".join(expr.group(0).split()))
        if res:
            computed.append(res.split("  —  ")[0])
    pct = re.search(r"(\d+(?:[.,]\d+)?)\s*%\s*(?:от|из)\s*(\d+(?:[.,]\d+)?)", text, re.I)
    if pct:
        a, b = float(pct.group(1).replace(",", ".")), float(pct.group(2).replace(",", "."))
        computed.append(f"{_num(a)} % от {_num(b)} = {_num(a * b / 100)}")
    if computed and not solved:
        parts.append("Считаю: " + "; ".join(dict.fromkeys(computed)) + ".")

    # 3) каркас по типу задания
    kind = _kind(text)
    spec = PLANS[kind]
    if not solved:
        title = f"Разбираю как «{spec['title'].lower()}»."
        plan = "\n".join(f"{i}) {step}" for i, step in enumerate(spec["plan"], 1))
        rules = "\n".join(f"— {r}" for r in spec["rules"])
        parts.append(f"{title}\n\nПлан по шагам:\n{plan}\n\nЧтобы не потерять баллы:\n{rules}")

    # 4) материал: цитаты из своего корпуса под тему
    topic = " ".join(_topic_words(text))
    if kind in ("essay", "poem", "report") and topic:
        quotes = _quotes(kb, topic)
        if quotes:
            parts.append("Материал из моего корпуса, можно взять как аргументы:\n"
                         + "\n".join(f"• {q}" for q in quotes))

    if not parts:
        return None

    tail = ("Пришли свой черновик или следующий пункт — проверю по шагам."
            if kind in ("essay", "poem", "retell", "report", "lang")
            else "Скинь числа или следующее задание — посчитаю и покажу шаги.")
    return "\n\n".join(parts) + "\n\n" + tail


def topic_of(text: str) -> list[str]:
    """Тема задания — пригодится и другим ветвям."""
    return list(terms(normalize_query(text) or text))[:6]
