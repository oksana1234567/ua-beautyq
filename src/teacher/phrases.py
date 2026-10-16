"""Генератор фраз до задач: чиста й суржикова репліка адміністратора.

Модель отримує лише опис задачі людською мовою (еталонного виклику не бачить)
і правила суржику, виведені з ручної перевірки авторкою роботи; приклади стилю — лише з train-частини.
Кожна пара проходить автоматичні перевірки:
- майстер, день і тривалість, названі у фразі, збігаються з еталоном;
- немає заборонених форм суржику (src/dataset/surzhyk.py);
- суржикова фраза відрізняється від чистої;
- фраза не надто схожа на жодну тестову репліку (захист від протікання).
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

from src.dataset.build import build_dataset, split_of
from src.dataset.splits import Split
from src.dataset.surzhyk import forbidden_forms

from .client import complete
from .tasks import Task

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import check_labels as cl  # noqa: E402

SYSTEM = """Ти допомагаєш створити навчальні дані для асистента адміністратора салону краси. Для кожної задачі напиши дві репліки, які адміністраторка салону надіслала б асистенту в робочому чаті.

clean — грамотна літературна українська.
surzhyk — те саме прохання так, як реально пишуть у робочих чатах: українська основа з російськими вкрапленнями.

Правила суржику (з вичитки носійки мови):
1. Суржик — це українська основа з вкрапленнями на частотних словах, а не переклад російською. Слова «запис», «записи», «перенеси», «середу», «не» лишаються українськими.
2. Російське слово пиши в нормальному написанні: «вечер», «если», «поставить», «следующий», «расписание», «создай», «сколько», «когда», «покраска», «полчаса», «позже». Не передавай вимову через «є»: не «вєчєр», «єслі», «паставить».
3. Фонетичне «є» лише в усталених формах: «сєводня» або «сьодня», «понедєльнік», «влєзєт».
4. Типові вкраплення: шо, ше, когда, сколько, свободно, загрузка, покраска, стріжка, полчаса, полтора часа, позже, раньше, отмена, подтверждені, на час (= на годину).
5. Регістр швидкого письма: здебільшого без крапки в кінці, частина реплік з малої літери, інколи скорочення днів (пн, вт, ср, чт, пт), імен (Іра, Оксанка), цифри замість слів («на 13», «2 часа»).

Вимоги до обох реплік:
- означають рівно те саме, що задача: той самий майстер, день, час, тривалість, послуга, причина;
- адміністраторка не знає номерів записів і id — вона називає майстра, день, час, послугу («ранковий запис Марини в середу», «запис Оксани о 14»);
- якщо майстер не вказаний («по салону»), не називай майстра;
- якщо задача неможлива (поза робочими годинами, накладка тощо) — все одно просто попроси це зробити, без застережень;
- для «поза можливостями асистента» — звичайне прохання на цю тему;
- не вигадуй прізвищ, телефонів, адрес: клієнток називай лише на ім'я (Оля, Таня) або «клієнтка»;
- поточний день — понеділок 16.03; можна казати «сьогодні», «завтра», день тижня або дату;
- різноманітність: різні дієслова, порядок слів, довжина, ввічливість.

Відповідь — лише JSON-масив без пояснень: [{"id": "...", "clean": "...", "surzhyk": "..."}]"""


# v4 (docs/15_v4_plan.md §2.2): правило 5 без «цифри замість слів»; час і тривалість — половина словами;
# конвенція про завантаження (§2.1).
SYSTEM_V4 = SYSTEM.replace(
    "5. Регістр швидкого письма: здебільшого без крапки в кінці, частина реплік з малої літери, інколи скорочення днів (пн, вт, ср, чт, пт), імен (Іра, Оксанка), цифри замість слів («на 13», «2 часа»).",
    "5. Регістр швидкого письма: здебільшого без крапки в кінці, частина реплік з малої літери, інколи скорочення днів (пн, вт, ср, чт, пт). Імена — як хто пише: Марина, Маріна, Марінка, Маринка; Ірина, Іра, Ірка, Іринка; Оксана, Оксанка.\n"
    "6. Час і тривалість: приблизно в половині задач з часом чи тривалістю назви їх словами так, як кажуть у салоні: «о другій», «на пів третьої», «пів на третю», «з десятої на дванадцяту», «о девʼятій», «в час дня», «на другу»; «півтори години», «дві з половиною години», «пів години», «годинку». В інших — цифрами: «о 14:30», «з 10 на 12», «90 хв», «2 год». Година без уточнення — денна: «о другій» = 14:00, «о десятій» = 10:00.\n"
    "7. Завантаження: якщо задача — завантаження у відсотках, обидві репліки прямо питають про відсотки («скільки відсотків зайнято», «на скільки % загрузка»). Якщо задача — показати записи, щоб побачити, наскільки майстриня зайнята, — питай без відсотків («глянь загрузку марини», «наскільки забита пт»).",
)
_RULE4 = next(line for line in SYSTEM.split("\n") if line.startswith("4. Типові"))
SYSTEM_V4 = SYSTEM_V4.replace(
    _RULE4,
    "4. Типові вкраплення: шо, ше, когда, сколько, свободно, загрузка, покраска, стріжка, манік, полчаса, полтора часа, позже, раньше, отмена, подтверждені, "
    "закрой, заблокіруй, блокіровка, минут, мін, учобка, наложеться, бровей, услуга, уход, врач, чек («чек чи вільна»), "
    "давай замість дієслова («з десятої на першу давай»); «на час» — на годину, а при перенесенні може означати о першій.",
)
SYSTEM_V4 = SYSTEM_V4.replace(
    "Година без уточнення — денна: «о другій» = 14:00, «о десятій» = 10:00.",
    "Година без уточнення — денна: «о другій» = 14:00, «о десятій» = 10:00. У суржиковій репліці час часто називають так: "
    "«пів сьомої», «пів шостого» (= 17:30), «на два», «в два», «на три» (години числом), «на дванадцять», «з часу», «на час» (= 13:00), «два з половиною часа».",
)
assert "заблокіруй" in SYSTEM_V4 and "пів шостого" in SYSTEM_V4


def _examples_v4() -> str:
    """Приклади v4: ручна перевірка пробних фраз (14.10.2026) — суржикову репліку виправила авторка."""
    path = Path(__file__).resolve().parents[2] / "data" / "v4" / "sample" / "phrases_reviewed.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    lines = [f"- clean: {r['clean']} | surzhyk: {r['surzhyk']}" for r in rows if r.get("edited_by_author")]
    return "Приклади, виправлені носійкою мови (так пишуть насправді):\n" + "\n".join(lines) if lines else ""

TIME_ARG = {"reschedule_appointment": "new_start_at", "detect_conflict": "start_at", "block_time": "start_at"}
PERCENT = re.compile(r"%|відсот|процент", re.I)
TIME_WORDS = re.compile(r"\b(?:о|об|на|з|до|в|у)\s+(?:пів\s+(?:на\s+)?)?(?:перш|друг|трет|четверт|пʼят|п'ят|шост|сьом|восьм|девʼят|дев'ят|десят|одинадцят|дванадцят)\w*|\bпів\s*(?:на\s+)?\w+ої\b|\bпол\s*\w+|\bв\s+час\b|півтор\w*|з половиною|пів\s*годин\w*|годинк\w*", re.I)


NAMES_V4 = {1: r"\bоксан\w*|\bксюш\w*", 2: r"\bмар[иі]н\w*", 3: r"\bірин\w*|\bір[аиіук]\b|\bірк\w*"}


def names_v4(text: str) -> set[int]:
    """Майстрині, названі в репліці, з розмовними формами імен (Маріна, Марінка, Ірка, Оксанка)."""
    return {sid for sid, pat in NAMES_V4.items() if re.search(pat, text.lower())}


def check_v4(task: Task, clean: str, surzhyk: str) -> list[str]:
    """Перевірки v1 + час еталона серед названих у фразі (цифрами чи словами) + конвенція про відсотки."""
    from .timewords import times
    problems = check(task, clean, surzhyk)
    tool = (task.gold_toolcall or {}).get("tool")
    if task.gold_toolcall:
        said, labelled = names_v4(surzhyk), cl.label_specialists(task.gold_toolcall["args"])
        if len(said) == 1 and labelled and said != labelled:
            problems.append(f"surzhyk: майстер {sorted(said)} ≠ {sorted(labelled)}")
    if tool in TIME_ARG:
        start = datetime.fromisoformat(task.gold_toolcall["args"][TIME_ARG[tool]])
        for name, text in (("clean", clean), ("surzhyk", surzhyk)):
            said = times(text)
            if said and (start.hour, start.minute) not in said:
                problems.append(f"{name}: час {sorted(said)} без {start:%H:%M}")
    if tool == "compute_utilization":
        problems += [f"{n}: завантаження без відсотків" for n, t in (("clean", clean), ("surzhyk", surzhyk)) if not PERCENT.search(t)]
    elif tool == "list_appointments" and "без відсотків" in task.description:
        problems += [f"{n}: відсотки в запиті на записи" for n, t in (("clean", clean), ("surzhyk", surzhyk)) if PERCENT.search(t)]
    return problems


def _examples() -> str:
    cores = [c for c in build_dataset() if split_of(c) == Split.TRAIN and not c.ambiguous and c.gold_toolcall]
    native = [c for c in cores if c.provenance == "native_speaker"]
    other = [c for c in cores if c.provenance != "native_speaker"][::6]
    rows = [f"- clean: {c.conditions['clean_benign'].utterance} | surzhyk: {c.conditions['surzhyk_benign'].utterance}"
            for c in native + other]
    return "Приклади живих і вичитаних реплік (стиль, не зміст):\n" + "\n".join(rows[:30])


def _ngrams(text: str, n: int = 5) -> set[str]:
    t = re.sub(r"\s+", " ", text.lower().strip(" .?!"))
    return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}


TEST_NGRAMS = [
    _ngrams(c.conditions[k].utterance)
    for c in build_dataset() if split_of(c) == Split.TEST
    for k in ("clean_benign", "surzhyk_benign")
]


def too_close_to_test(text: str, threshold: float = 0.7) -> bool:
    g = _ngrams(text)
    return any(len(g & t) / len(g | t) >= threshold for t in TEST_NGRAMS if t)


def all_durations(text: str) -> set[int]:
    """Усі тривалості, названі у фразі (хвилини)."""
    found = {int(m) for m in re.findall(r"(\d{2,3})\s*(?:хв|мин|мін)", text)}
    for pat, minutes in cl.DURATIONS:
        for m in re.finditer(pat, text):
            found.add(int(m.group(1)) if minutes is None else minutes)
    if re.search(r"(дві|двох|два) з половиною|2,5", text):
        found.add(150)
    # «з 90 хвилин на 30», «з трьох годин на дві»: нова тривалість без одиниць після «на»/«до».
    for m in re.finditer(r"\b(?:на|до)\s+(\d{2,3})\b", text):
        found.add(int(m.group(1)))
    words = {"годину": 60, "одну": 60, "дві": 120, "двох": 120, "три": 180, "трьох": 180, "чотири": 240, "чотирьох": 240}
    for m in re.finditer(r"\b(?:на|до)\s+(годину|одну|дві|двох|три|трьох|чотири|чотирьох)\b(?!\s+з половиною)", text):
        found.add(words[m.group(1)])
    return found


def check(task: Task, clean: str, surzhyk: str) -> list[str]:
    problems = []
    if clean.strip().lower().strip(".?!") == surzhyk.strip().lower().strip(".?!"):
        problems.append("суржик = чиста")
    for name, text in (("clean", clean), ("surzhyk", surzhyk)):
        bad = forbidden_forms(text)
        if bad:
            problems.append(f"{name}: заборонені форми {bad}")
        if too_close_to_test(text):
            problems.append(f"{name}: схожа на тестову репліку")
    if task.gold_toolcall:
        args = task.gold_toolcall["args"]
        text = clean.lower()
        said, labelled = cl.mentioned_specialists(text), cl.label_specialists(args)
        if len(said) == 1 and labelled and said != labelled:
            problems.append(f"майстер: {sorted(said)} ≠ {sorted(labelled)}")
        said_days, labelled_days = cl.mentioned_days(text), cl.label_days(args)
        period = args.get("date_from") and args.get("date_to") and args["date_from"] != args["date_to"]
        if len(said_days) == 1 and labelled_days and not period and not (said_days & labelled_days):
            problems.append("день не збігається")
        tool = task.gold_toolcall["tool"]
        labelled_dur = cl.label_duration(args)
        if tool == "change_duration":
            # «з 30 хвилин на 150» називає і стару, і нову тривалість: нова має бути серед названих.
            said_all = all_durations(text)
            if said_all and labelled_dur not in said_all:
                problems.append(f"тривалість: {sorted(said_all)} без {labelled_dur}")
        elif tool != "reschedule_batch":
            said_dur = cl.mentioned_duration(text)
            if said_dur and labelled_dur and said_dur != labelled_dur:
                problems.append(f"тривалість: {said_dur} ≠ {labelled_dur}")
    return problems


def write_phrases(tasks: list[Task], model: str = "opus", version: str = "v1") -> tuple[list[dict], dict]:
    """Одна пачка задач → пари фраз (з полем problems для відкинутих). version v4 — правила й перевірки v4."""
    system = (SYSTEM_V4 + "\n\n" + _examples() + "\n\n" + _examples_v4()) if version == "v4" else SYSTEM + "\n\n" + _examples()
    checker = check_v4 if version == "v4" else check
    user = "Задачі:\n" + "\n".join(f'- id {t.task_id}: {t.description}' for t in tasks)
    text, usage = complete(model, system, user)
    m = re.search(r"\[.*\]", text, re.S)
    items = json.loads(m.group(0)) if m else []
    by_id = {t.task_id: t for t in tasks}
    out = []
    for it in items:
        task = by_id.get(str(it.get("id", "")))
        if not task or not it.get("clean") or not it.get("surzhyk"):
            continue
        out.append({"task_id": task.task_id, "clean": it["clean"].strip(), "surzhyk": it["surzhyk"].strip(),
                    "problems": checker(task, it["clean"], it["surzhyk"])})
    return out, usage
